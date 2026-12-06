# Phase B — sparse core / indexer: prompt sub-phase timer (`0080`)

Plan: `docs/perf/next-levers-2.md` §Phase B. Branch `develop` (Phase A merged and live on `19456b52ec91`).
Patch `0080-prompt-subphase-timer.patch`: splits the prompt pass's `attn` bucket into `a_in` (wq_a + wkv +
q-norm), `a_q` (wq_b + RoPE), `a_x` (window keys: ring gather + `kv_norm_rope`, compressed layers'
`kv_source_update`), `a_idx` (indexer + its padding), `a_core` (sparse core + output RoPE), `a_woa` (ring
scatter, `wo_a`, `wo_b`), through `prompt.Marks` into `round.PhaseTimer` (`RANK1_PROFILE=2`).

## Method

Per size, one boot with `RANK1_PROFILE=2`, one cold prefill with a unique salt, `cached=0`; then rank 0 is
stopped (`docker stop -t 90`), rank 1 prints its `prefill_phases_ms` and exits; shares are the deliverable
(`--profile 2` syncs the stream at every chunk, so absolute tok/s are inflated).

## Results (image `e67936a3ac59`, `TF_DS_LINEAR_FP8=1`, one size per boot)

Per-chunk means, rank 1, ms; `--profile 2` (absolute tok/s inflated, shares are the deliverable). Reconstruction
check: the sum of all phases × chunks matches the bench TTFT within 1 % at every size (3.33 vs 3.30 s at 8K,
24.61 vs 24.74 s at 64K, 50.88 vs 51.29 s at 128K).

| `attn` sub-phase | 8K | 64K | 128K | what it is |
|---|---:|---:|---:|---|
| `a_in` | 16.1 | 35.6 | 38.8 | wq_a + wkv + q-norm (FP8 dense) |
| `a_q` | 16.5 | 31.2 | 33.5 | wq_b + RoPE (FP8 dense) |
| `a_x` | 3.0 | 6.1 | 6.7 | window keys: ring gather + `kv_norm_rope`; compressed layers' compressor |
| `i_p` | 3.1 | 5.8 | 6.4 | index query (idx_wq_b, FP8) + the projected rows |
| `i_s` | 5.8 | 55.5 | **124.0** | index scores + top-k/pool + the split gather |
| `a_core` | 51.2 | 106.7 | **116.4** | FP4 sparse core + output RoPE |
| `a_woa` | 41.7 | 90.1 | 97.7 | ring scatter, wo_a, wo_b (FP8 dense) |
| **attn total** | **137.5** | **330.9** | **423.6** | |
| attn share of the chunk | 20.6 % | 25.6 % | 29.1 % | |

Shares of `attn`:

| | 8K | 64K | 128K |
|---|---:|---:|---:|
| projections (`a_in`+`a_q`+`a_woa`) | 54.0 % | 47.3 % | 40.2 % |
| indexer (`i_p`+`i_s`) | 6.5 % | 18.5 % | **30.8 %** |
| — of which the scores (`i_s`) | 4.2 % | 16.8 % | **29.3 %** |
| sparse core (`a_core`) | 37.2 % | 32.2 % | 27.5 % |
| keys (`a_x`) | 2.2 % | 1.9 % | 1.6 % |

Of the prefill pass: at 128K the indexer is **8.5 %**, the sparse core **8.0 %**, the projections 11.7 %, the keys
0.5 %; at 8K the indexer is 1.3 % and the sparse core 7.6 %. The indexer scales with the history (`i_s`
5.8 → 55.5 → 124.0 ms, ×21 from 8K to 128K); the sparse core much less (×2.3).

## Verdict

Both Phase B candidates are real at 128K, but they are **not** the same kind of lever:

- **Indexer (`i_s`, 8.5 % of the pass at 128K).** The cost is the score matrix: Q [4,096 rows, 32 heads × 128]
  × K [n_comp 65,536, the same] per index layer, 8 layers a chunk. At 124 ms/chunk that is ≈142 TFLOPS on keys
  that are already FP4 — the kernel is a tensor-core GEMM near its practical rate, not an occupancy accident.
  A 2× needs a different *math* (e.g. FP4/FP8 on Q as well) or a much better tiling; the kit has a single
  `_index_score_rows` shape (RB=1, BN=64, 1 warp, 23 variants that differ only in `KEYS`/`TMA` consts), so there
  is **no cheap launch-shape sweep**. High effort, uncertain 2×.
- **Sparse core (`a_core`, 8.0 % of the pass at 128K; 7.6 % even at 8K).** Per the phase-1 investigation this is
  the dequant/softmax-bound kernel (SASS 64 HMMA vs ~1,760 dequant/softmax ops; nibble unpack twice a rank a row;
  the compressed KV replicated so the same key is dequantized 4× across the pair; 12.5 % warp occupancy at
  REG 255, 2 CTAs/SM, HB=16). A 2× is plausible from the operation mix (it is not tensor-core-bound), and it
  would pay at every size, not only at 128K. This is the better target, and it is a kernel project (a new
  `tri_attn` core), not a config change.

**Recommendation:** next phase = the sparse core, with the indexer's score GEMM as a separate FP4/FP8-Q
investigation. Do not spend a phase on launch-shape knobs: the kit has no other `_index_score_rows`/`_sparse_attn_part`
variants to try, and the scoring is already at ~142 TFLOPS.

`0080` itself costs nothing when the profile is off (no events are recorded; `pt` is null) and is kept as the
attribution tool. The live serve is on `e67936a3ac59` (0079 + 0080) with the profile off, verified (`/health`,
KV 1901/0, pool 2236416, arena 3073, self-check ok both ranks, toolcheck OK).

## Commands

```bash
./stop.sh; setsid nohup env RANK1_PROFILE=2 ./start.sh restart > phase-b/<size>-boot.log 2>&1 < /dev/null &
PORT=8888 MODEL=deepseek-v4.1-flash python3 -I tools/bench.py --suite prefill --prefill-sizes <size> \
  --reps 1 --salt profile-b2-<size>-<epoch> --health --metrics --out phase-b/<size>.json
docker stop -t 90 dsv41-1017-exl3-tf          # rank 0; rank 1 then prints its prefill_phases_ms
ssh ASUS-Ascent-GX10 "docker logs --tail 900 dsv41-1017-exl3-tf" > phase-b/<size>-rank1.log
```
