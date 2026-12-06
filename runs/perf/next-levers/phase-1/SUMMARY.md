# Phase 1 — attention investigation (read-only) — SUMMARY

Branch `perf/next-levers` @ d4f6874. **No boot, no image, no serve change**; `.env` sha256
`7afb273d…` and `scripts/local.sh` sha256 `2da6768c…` unchanged (verified before/after).

Sources: engine `fbbc97132cd0` (clone in `/tmp/opencode/tensorfold-src`), kit `abe07c7d509a`
(`~/.cache/huggingface/tensorfold-dsv41/kit-abe07c7d`), vLLM kit `98341aa`. Phase numbers reused from
`runs/perf/prefill-profile-2026-12-05/` (not re-run).

**Answer: the `attn` phase is not KV decode.** It wraps `prompt.attention()`: 5 EXL3 dense projections
(1,394.6 MMAC/row/rank; `wq_b` 21.0 of 34.9 per layer), the FP4 sparse core (805.3 MMAC/row; 640 keys
always, `HB=16`, REG 255 → 2 CTAs/SM), and the indexer on 8/40 layers (105 → 1,745 MMAC/row with
context; 1-warp CTAs). All-gather is the separate `gather_a` phase. KV is already 4.5 b/elem
(FP4 codes + 16-block scales), so FP8 KV would grow it. Fit of the profile's µs/attn-row:
**107.9 + 1.95e-4·N** (constant = projections + sparse core; context term = indexer + KV working-set
misses). Time split ≈ 8K 60/35/2 %, 128K 50/30–45/10–20 % (dense/sparse/index).

**No-go for an attention/KV branch.** Real lever: FP8/MXFP8 on the five projections (~15–16 % of
prefill; +3.5–5 % overall at 1.3–1.5×), the deferred FP8-dense branch. Sparse core 2× ≈ +4.5 %;
indexer 2× ≈ +2.9 % at 128K only, and needs a sub-phase timer first.

Files: `docs/perf/attention-investigation.md` (full write-up); `sparse_attn_ops.txt`,
`index_score_ops.txt` (nvdisasm tallies), `aot_variants.txt` (kit kernel shapes),
`sparse_attn_res.txt`, `index_score_res.txt` (REG/smem), `profile_phases.txt` (the four 12-05
`prefill_phases_ms` lines).
