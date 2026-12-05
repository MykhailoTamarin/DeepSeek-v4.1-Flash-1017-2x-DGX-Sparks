# Prefill profile → next-lever plan (2026-12-05)

Branch: `perf/prefill-profile` @ `e87e187` (forked from `develop` `d310269`; `develop` untouched).
Evidence: `runs/perf/prefill-profile-2026-12-05/REPORT.md` + `SUMMARY.md` (44 files, one boot per size,
`RANK1_PROFILE=2`, image `35c3eeadf58b`, FP8 MoE on).

## What the profile says

Shares at 8K/32K/64K/128K (the deliverable; `--profile 2` inflates absolute tok/s by 11.7–17.3 %):

| Phase | 8K | 32K | 64K | 128K |
|---|---:|---:|---:|---:|
| **attn** | 24.6 % | 26.9 % | **28.3 %** | **31.7 %** |
| **moe** | **32.6 %** | **28.8 %** | 27.3 % | 26.0 % |
| **engram** | 21.1 % | 22.6 % | 23.2 % | 21.5 % |
| gather_a | 5.5 % | 5.6 % | 5.3 % | 5.3 % |
| gather_m | 5.8 % | 5.3 % | 5.2 % | 5.0 % |
| mix_ffn | 5.2 % | 5.5 % | 5.3 % | 5.3 % |
| mix_attn | 5.0 % | 5.3 % | 5.3 % | 5.1 % |
| head | 0.1 % | 0.0 % | 0.0 % | 0.0 % |

- **8K/32K:** MoE is the largest phase. **64K/128K:** attention overtakes it; at 128K it is **31.7 %**.
- **Engram** is a flat **21–23 %** at every size. **Dense** (`mix_attn`+`mix_ffn`) is only **10.2–10.8 %**;
  gathers **10.3–11.3 %**; head negligible.
- The 8K→128K move is attention **+7.2 pp**, MoE **−6.7 pp**; everything else is flat.
- The profile reconstruction matches bench TTFT to ≤1.3 %; the restore is clean (`35c3eeadf58b`,
  KV 1901/0, pool 2236416, arena 3053, no `--profile`, toolcheck OK, smoke OK).

## Ranking (128K, expected overall prefill gain)

| Lever | Share | Improvement | Overall | Effort | Decision |
|---|---:|---|---:|---|---|
| Attention kernel / KV decode | 31.7 % | 1.2× | +5.6 % | high | **investigate read-only first** |
| Attention kernel / KV decode | 31.7 % | 1.5× | +11.9 % | high | if the bottleneck is clear |
| Engram dedup/prefetch | 21.5 % | 20 % less | +4.5 % | medium | **next branch** |
| Engram dedup/prefetch | 21.5 % | 30 % less | +6.9 % | medium | if dedup/prefetch lands |
| MoE shared-expert/K=2/2 tuning | 26.0 % | 10 % less | +2.7 % | medium | after Engram |
| MoE shared-expert/K=2/2 tuning | 26.0 % | 20 % less | +5.5 % | medium | if the ratios improve |
| FP8 dense (`mix_attn`+`mix_ffn`) | 10.4 % | 1.5× | +3.6 % | high | **defer** |
| FP8 dense | 10.4 % | 2× | +5.5 % | high | only if the above are blocked |
| Gathers | 10.3 % | 10 % less | +1.1 % | low | do not chase |
| mHC / bf16 partial | — | — | — | — | dead (blocked/rejected) |

At 8K the order is similar but MoE is larger: 10 % MoE less = +3.4 %; attention 1.2× = +4.3 %;
Engram 20 % less = +4.2 %.

## Next branch: `perf/engram-dedup-prefetch`

Fork from `perf/prefill-profile` after this plan commit. No `develop`.

**What.** Add in-block dedup and next-block prefetch to the Engram read path; keep O_DIRECT/AIO.
The vLLM perf3 reference did O_DIRECT + AIO + in-block dedup + prefetch; our engine already has
O_DIRECT/AIO, so dedup/prefetch is the remaining piece. The `engram` phase is 21–23 % at every size,
so a 20–30 % reduction is +4.5–6.9 % overall.

**Implementation sketch.**
- One switch `TF_DS_ENGRAM_FAST` (default off) or two (`_DEDUP`, `_PREFETCH`); per-boot env only.
- Dedup: hash/sort the row indices of a block, read each unique row once, broadcast to the members.
- Prefetch: issue the next block's reads before the current block's compute; keep the AIO ring.
- Self-check/fallback: compare the Engram output/rows against the current path on the first calls;
  any mismatch/error disarms to the current path for the process.
- `zig build test`; `bash -n start.sh scripts/*.sh`.

**Test plan.**
1. Build the image on the head (`PREPARE=1 ./start.sh restart`, detached); boot with the switch off
   and on; check `/health`, both containers, both ranks' logs for memguard/stall/pair-broken/DISABLED/
   NCCL timeout/OOM/swap.
2. A/B on one image, same salt, spill 64, NCCL bundle, 2,190/2,184 MHz:
   - prefill 8K/32K/64K/128K, 3 reps, `cached=0`:
     `PORT=8888 MODEL=deepseek-v4.1-flash python3 -I tools/bench.py --suite prefill \
      --prefill-sizes 8192,32768,65536,131072 --reps 3 --salt "$SALT" --health --metrics \
      --out runs/perf/engram-dedup-prefetch/prefill-<off|on>.json`
   - decode/multi 1/2/4, 5 reps; TTFT 64/100/128, 10 reps;
   - `validate` 8/8, `toolcheck` OK, `needle` CORRECT; `exact` differences recorded (not identity);
   - both ranks: KV/pool/arena, MemAvailable, memguard/stall/pair-broken/OOM/swap.
3. Optional attribution: one `RANK1_PROFILE=2` boot per arm at 128K to confirm the `engram` phase
   drops; do not use the profiled tok/s for the A/B (it syncs every chunk).
4. Gates: the `engram` phase drops; the overall prefill gain is above boot noise; decode/TTFT
   non-inferior; quality passes; memory/KV/pool unchanged; no errors. If not, disarm and reject.
5. Adopt on the branch only; do not merge to `develop`. Restore the live serve to `35c3eeadf58b`
   after the tests.

**Expected.** +4–7 % prefill; medium effort. Evidence under `runs/perf/engram-dedup-prefetch/`.

## Parallel read-only: attention investigation

The `attn` phase is the biggest at 64K/128K. Before any attention branch, answer:
- Is the `attn` phase dominated by the **KV decode** (EXL3 compressed planes), the **MMA**, the
  **sparse indexer**, or the **all-gather**? (`gather_a` is separate; `mix_attn` is the projections.)
- How does the engine's attention/KV path compare with the vLLM kit's FlashMLA/FP8 KV? The vLLM kit's
  KV is FP8; ours is EXL3 2.9 bpw compressed. A port would be high effort and a quality risk.
- What is the realistic speedup: 1.2× (+5.6 %), 1.5× (+11.9 %), or less?

Read the engine's attention/KV/indexer code and the vLLM kit's `docker/patch/` attention; write
`docs/perf/attention-investigation.md` with the bottleneck and a go/no-go. No serve change, no boot.
Do not start the attention branch until the bottleneck is identified.

## After Engram: MoE tuning

The `moe` phase is 26–32.6 % even after FP8; the shared expert and K=2/2 calls run at 1.2–1.6× vs
the routed 1.9–2.6×. Tune the work-list/tile for the shared expert and K=2/2 (more blocks or a
different tile), keep the self-check, and A/B. Expected +2–5 %; medium. This is the largest phase at
8K/32K, so it helps short prompts. Branch `perf/moe-fp8-tuning`, from `perf/prefill-profile` or the
Engram branch after its A/B.

## Deferred: FP8 dense

`mix_attn`+`mix_ffn` are only 10.2–10.8 %; a 1.5× FP8 dense path is +3.6 %, a 2× is +5.5 %. The
FP8 MoE infrastructure (decode/MMA/scales/self-check) can be reused, but the dense `linear` path is a
new dispatch and a high-effort branch. Defer until attention/Engram/MoE are done, or do it only if
the user wants a 3–5 % win.

## Do not do

- **Gathers:** 10.3 %; the bf16 MoE partial measured +0.3–0.7 % and was rejected; not the bottleneck.
- **mHC:** blocked on a gather-aware `post_li.xin`; ~0.5 %; defer.
- **bf16 MoE partial:** rejected.
- **Settled/rejected:** mask-bits `0075`, 8,192-row passes, `ROUND_ROWS=32`, tokenizer memo `0077`,
  `TF_DS_PREFILL_SLICE=5`, T25 0.1/0.2, `NCCL_PROTO=Simple` (`^LL128` blocked by the allowlist),
  `engram-512b`/`ENGRAM_LEAD`, KV shard with display, EAQ mixed pack (quality), PR #94.

## Branch / commit policy

- All work stays off `develop`; the profile branch is `perf/prefill-profile`; the next branch
  `perf/engram-dedup-prefetch` forks from it. Do not merge to `develop`.
- One branch per boot sequence; no stacking; per-boot env; detached restarts; restore the live serve.
- `LOCAL.md` records the profile in §3.27/§6.1; the file is 167 lines; a docs compaction is still
  pending (fold older §5/§6.1 detail) — do it on this branch, not `develop`.
- Evidence under `runs/perf/`; never delete it.
