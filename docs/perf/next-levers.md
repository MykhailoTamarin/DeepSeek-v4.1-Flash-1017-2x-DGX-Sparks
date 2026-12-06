# perf/next-levers — attention investigation → sequential trellis reuse → single-stream decode

Branch: `perf/next-levers` (forked from `perf/moe-fp8-weight-reuse` @ `26d1160`; `develop` untouched).
Status: **program — three sequential phases; stop, restore, commit after each.**

Read first: `LOCAL.md` §1–§4, §3.27–§3.30; `docs/perf/prefill-profile-next-plan.md`;
`runs/perf/moe-fp8-weight-reuse/REPORT.md` + `SUMMARY.md`.

**Do NOT redo:** §3.28 Engram dedup/prefetch (dead), §3.29 FP8 MoE `gu` stage/occupancy (flat),
§3.30 96-row wide tile (slower). The live serve is `35c3eeadf58b`; `.env` and `scripts/local.sh` must
stay byte-identical (`7afb273d…` / `2da6768c…`). Per-boot env only, detached restarts, boot checks per
`LOCAL.md` §4, restore `35c3eeadf58b` after **each** phase. No `develop` or other branch.

## Order

1. **Phase 1 — attention investigation** (read-only; no boot; ~1–2 h).
2. **Phase 2 — sequential trellis reuse** (A/B; expected −10 % moe = +2.6–3.3 %; ~3–4 h).
3. **Phase 3 — single-stream decode speculation/round rows** (A/B; decode lever; ~3–4 h).
4. **FP8 dense — not in this run.** Separate branch/approval; only ~10.4 % of prefill and high effort.

Stop after each phase, commit/push, restore the live serve, and report. Do not stack phases in one boot.

## Phase 1 — attention investigation (read-only)

The `attn` phase is **31.7 %** at 128K, 28.3 % at 64K, 24.6 % at 8K; `gather_a` is 5.3 %, `mix_attn` 5.1 %.
The engine's KV is EXL3 2.9 bpw compressed planes; the vLLM kit's KV is FP8. Before any attention branch:

- Read the engine's attention/KV decode/sparse-indexer code (find it in the TensorFold tree under
  `zig/src/families/dsv41/`; inspect before editing) and the vLLM kit's FlashMLA/FP8 KV in its
  `docker/patch/`.
- Answer: is the `attn` phase dominated by the **KV decode**, the **MMA**, the **sparse indexer**, or the
  **all-gather**? What is the realistic speedup — 1.2× (+5.6 % overall), 1.5× (+11.9 %), or less?
- Write `docs/perf/attention-investigation.md` with the bottleneck, the evidence, and a go/no-go for a
  future attention branch. **No serve change, no boot.**
- If the bottleneck is the KV decode and the fix is a pack/FP8-KV change (high risk), report and stop;
  do not start an attention branch without approval.
- Commit and push the investigation doc to `perf/next-levers`.

## Phase 2 — sequential trellis reuse (A/B)

The 0078 96-row tile halved the trellis decodes but was 1.9–3.3 % slower: 6×16-row accumulators =
96 floats/thread → 236–243 regs → 1 CTA/SM. The next cut keeps the **64-row tile and 64-row accumulator
footprint**, but processes the two 64-row items of a 96-row expert **sequentially in the same CTA**,
reusing the decoded trellis in shared memory. The weight bytes are read once; occupancy stays 2 CTA/SM;
the 32-row item gets its own epilogue.

- Add `TF_DS_MOE_FP8_TRELLIS_REUSE=1` (default off; unset = the 0075 64-row path). Per-boot env only;
  both ranks; do not edit `.env`/`scripts/local.sh`.
- Keep the FP8 decode/scales and the first-call self-check; the output must stay in the FP8 band
  (`cos >= 0.996`, `rms <= 0.08`); any mismatch/error disarms.
- Add `0079-moe-fp8-trellis-reuse.patch`; update `zig/patches/README.md`.
- `zig build test` (expect the same environment failures); `bash -n start.sh scripts/*.sh`.
- Build the image on the head; boot off/on; boot checks per `LOCAL.md` §4; **warm control** (the first
  post-build boot is cold). A/B/A at 8K/32K/64K/128K, 3 reps, `cached=0`; decode/multi 1/2/4, 5 reps;
  TTFT 64/100/128, 10 reps; `validate` 8/8, `toolcheck` OK, `needle` CORRECT; self-check armed;
  KV 1901/0, pool 2236416; no memguard/stall/pair-broken/OOM/swap.
- Expected −10 % moe = **+2.6–3.3 %** prefill. If flat/slower, reject; restore; continue to Phase 3 only
  if the serve is clean. Update `LOCAL.md` §3/§5/§6.2; evidence under
  `runs/perf/next-levers/phase-2/`; `REPORT.md`/`SUMMARY.md`; commit/push.

## Phase 3 — single-stream decode speculation/round rows (A/B)

The branch summary's next: at one active request, rounds are ~2 rows, well under the 16-row gate; no
`PARALLEL` change. Inspect the round-rows gate and the draft path; try a smaller gate (4/8) or a
single-stream draft/round path behind `TF_DS_ROUND_ROWS`/a per-boot switch. Keep it env-only; both ranks.

- A/B/A on one image, warm control; decode/multi 1/2/4, 5 reps; TTFT 64/100/128, 10 reps; `validate`
  8/8, `toolcheck` OK, `needle` CORRECT; KV/pool/arena; no errors.
- Expected unknown; decode already ~62 tok/s (vLLM 53.9). If flat, reject; restore; report.
- Update `LOCAL.md` §3/§5/§6.2; evidence under `runs/perf/next-levers/phase-3/`; `REPORT.md`/`SUMMARY.md`;
  commit/push.

## Delivery (must)

- Stay on `perf/next-levers` for the whole program; do not create another branch for the phases.
- Commit each phase's implementation/patch, evidence, `REPORT.md`/`SUMMARY.md`, and the `LOCAL.md` update
  to this branch; push to `origin/perf/next-levers` after each phase.
- Do not push to `develop` or any other branch.
- If a phase is rejected or blocked, still commit/push its evidence and report; do not discard it.
- Report each phase's A/B, gates, evidence paths, and the final branch SHA.

## Safety

- One phase per boot sequence; no stacking; per-boot env; detached restarts; wait for `/health`.
- Restore `35c3eeadf58b` after every phase; `.env`/`scripts/local.sh` byte-identical; no test switches
  left in either container.
- Use `free -h` / `MemAvailable`, not `nvidia-smi` for memory.
- Never delete `runs/perf/`, checkpoints, images or worktrees.
- If any boot fails, memguard/stall/pair-broken/OOM appears, or a phase is blocked, stop and restore.
- Do not start FP8 dense in this run; it needs a separate branch/approval.

## Handoff prompt (for the Spark agent)

```text
You are the DGX Spark integration/test agent for the TensorFold DeepSeek-V4.1-Flash-1017 kit (2x DGX Spark).
Branch: perf/next-levers
File: docs/perf/next-levers.md
Read that file first and follow it exactly. Use the spark-testing skill.
Start from LOCAL.md §1–§4, §3.27–§3.30; do not redo §3.28 (Engram dedup/prefetch), §3.29 (FP8 MoE
gu stage/occupancy), or §3.30 (96-row wide tile).
Live serve is 35c3eeadf58b (develop d310269); .env and scripts/local.sh must stay byte-identical.
Per-boot env only, detached restarts, boot checks per LOCAL.md §4, restore 35c3eeadf58b after each phase.
Commit and push each phase's results to perf/next-levers (same branch); never push develop or another branch.
Report each phase's A/B, gates, evidence paths, and the final branch SHA.
```
