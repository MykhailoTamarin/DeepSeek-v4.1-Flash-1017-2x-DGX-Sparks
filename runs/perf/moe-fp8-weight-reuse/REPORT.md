# perf/moe-fp8-weight-reuse — 96-row gu tile: **REJECTED (2–3.5 % slower)**

Branch `perf/moe-fp8-weight-reuse` @ `90d7471` (+ the evidence commit). Image
`tensorfold-dsv41:exl3-tp2-ff98665cab9b` (= `develop d310269` + `0076` + `0077` + the new `0078`).
Plan: `docs/perf/moe-fp8-weight-reuse.md`. Served config: `CONTEXT=1048576`, `POOL=2236416`,
`PARALLEL=4`, `MAX_TOKENS=65536`, `SPILL_GIB=64`, `KV_SHARD=0`, `DISPLAY_KV_MIB=1920`,
`TF_DS_MOE_PREFILL_FP8=1`, NCCL bundle, `.env`/`local.sh` untouched (`7afb273d…`/`2da6768c…`).
Clocks 2,190 MHz head / 2,177 MHz worker.

## What was implemented (`0078-moe-fp8-weight-reuse.patch`)

The premise: in a 4,096-row pass the routed slots are `4096 × 6 / 256 ≈ 96` rows per expert, so the
64-row gate+up tile splits every expert into two items (64 + 32) and the trellis is decoded twice. `0078`
makes the tile `MT=96` (one item for a 96-row expert), with the work list built at 96 rows too:

- `gu_unit_fp8<KG, MT, STAGES, A2_FP8>` and `gu_kernel_fp8<KG, MT, STAGES, SLAB, MINB, …>`: `MT`,
  stage count, slab size and `__launch_bounds__` min-blocks are template arguments; the served
  `MT=64, 3 stages, SLAB=32, MINB=2` shape is unchanged and still instantiated (plus the 0077 `K=2 4-stage`
  and `K=5 2-stage`).
- Wide shape: `MT=96, 2 stages, SLAB=20, MINB=1`, smem 52,240 B (the 52,224 B two-half epilogue dominates).
- `tf_moe_fp8_prep` takes `mt1` at run time (64 or 96); item buffers stay sized for 64 (fewer items at 96).
- The epilogue is generalized to two halves of `MT/2` rows (48 rows, 6 rows per warp); Phase A, the
  `x_rot` slab and the scales follow `MT`.
- Switch `TF_DS_MOE_FP8_WIDE=1` (default off). FP8 decode, scales, epilogue math and the first-call
  self-check are unchanged.

Host compile (`nvcc 13.3 -arch=sm_121a -Xptxas -v`): **18 entry points, 0 spills**; the served shapes
use 128 registers (2 CTAs/SM), the wide shapes **243 (K=2) / 236 (K=5)** registers — i.e. exactly **one
CTA/SM**, because 6 × 16-row accumulator tiles are 96 floats/thread before any other state and the
2-CTA budget is 128.

## A/B (same image, switch per boot, warm control, spill 64, 4 streams)

Cold prefill, tok/s medians of 3, unique salt per boot (the first boot after the build was cold and is
not a control; A/B/A):

| arm | 8K | 32K | 64K | 128K |
|---|---:|---:|---:|---:|
| off (warm) | 2,699 | 2,926 | 2,955 | 2,699 |
| **on (`TF_DS_MOE_FP8_WIDE=1`)** | **2,605** | **2,850** | **2,871** | **2,642** |
| off2 (warm) | 2,689 | 2,914 | 2,949 | 2,688 |
| **wide vs mean(off, off2)** | **−3.3 %** | **−2.4 %** | **−2.8 %** | **−1.9 %** |

OFF↔OFF spread 0.2–0.4 %; the wide loss is 2–3.5 %, well outside it. Per-rep 128K: off 2,687..2,702,
on 2,631..2,652, off2 2,687..2,689.

Decode / TTFT (unchanged path): off 57.7 tok/s, multi 63.8/87.4/120.2, TTFT 200/240/250 ms; on 61.1,
58.7/85.7/121.8, 190/240/280; off2 60.9, 57.4/83.4/117.7, 190/240/250. The multi ranges (C1 57–64,
C4 118–122) are boot noise; the wide 128-token TTFT 280 ms is the only outlier and is not reproduced in
the prefill sizes.

## Gates

- `validate` 8/8 all passed; `toolcheck` OK; `needle` 131K **CORRECT** (off 125,559 tok / 46.70 s; on
  125,640 / 47.69 s); self-check armed on both arms.
- **Numerically bit-identical**: the self-check lines are exactly the 64-row path's —
  `max_rel 1.407e-3 / 1.666e-3`, `rms_rel 3.010e-2 / 2.809e-2`, `cos 0.999551 / 0.999671` — and `exact`
  is 44 cases, 0 errors, **0 failed** on the wide arm (off: 1 identity check `solo_2 == conc_2`).
  The wide tile changes bytes read, not arithmetic.
- Both ranks: KV **1901 display / 0 host**, pool `2236416`, arena `3053`, `the ranks agreed`, 0
  memguard/stall/pair-broken/OOM/swap in every arm; MemAvailable 9.8–10.1 GiB.

## Verdict — reject

The weight bytes do fall (one trellis decode per 96-row expert instead of two), but the 96-row tile can
only run at **1 CTA/SM**: 6 accumulator tiles are 96 floats/thread, and two CTAs/SM would need ≤128
registers total. The halved CTA count costs 2–3.5 % — more than the reuse saves. Last round's K=5 result
(1→2 CTAs flat) was the small shared group; the routed `gu` is not saturated enough for occupancy to be
free. The served 64-row shape is the right point for this kernel; a weight cut must reduce the
accumulator footprint (split-N / fp16 accumulation / a different decomposition), not just widen the tile.
`0078` stays on the branch only, off by default, no `develop` merge.

## Next levers (not this branch)

- 64-row `gu` remains optimal; a real weight-byte cut needs a smaller accumulator footprint.
- Single-stream decode: at one active request the rounds are ~2 rows, far under the 16-row gate; spend the
  idle stream budget on deeper speculation / more round rows (no `PARALLEL` change). Separate branch.

## Evidence

`runs/perf/moe-fp8-weight-reuse/{off,on,off2}/` (`prefill.json|.log`, `decode.json|.log`, `ttft.json|.log`,
`boot.txt`, `after.txt`, `rank0.log`, `rank1.log`, `errors.txt`; off/on also `validate.log`,
`toolcheck.log`, `needle.*`, `exact.*`), `restore/`, `preflight.txt`, `run_arm.sh`, `run_quick.sh`,
`REPORT.md`, `SUMMARY.md`, and the host-compile log (`host_compile.log`).

## Commands

```bash
PREPARE=1 setsid nohup ./start.sh restart > /tmp/opencode/moe-wide-build.log 2>&1 < /dev/null &   # ff98665cab9b
env -u TF_DS_MOE_FP8_WIDE setsid nohup ./start.sh restart > /tmp/opencode/moe-wide-off-boot.log 2>&1 < /dev/null &
TF_DS_MOE_FP8_WIDE=1 setsid nohup ./start.sh restart > /tmp/opencode/moe-wide-on-boot.log 2>&1 < /dev/null &
bash runs/perf/moe-fp8-weight-reuse/run_arm.sh on moe-wide-on
# off2: run_quick.sh with the switch unset
```

## Deviations

- The first boot after the build was cold; it was not measured. The control is a warm unset boot, and the
  A/B/A uses two warm controls (off, off2).
- The plan names `env -u TF_DS_MOE_FP8_WIDE PREPARE=0 restart` for the restore; the branch tree derives
  `ff98665cab9b`, so the restore switched the tree to `develop d310269` (derived `35c3eeadf58b`) first.
- The host compile is the engine kernel (`moe_prefill_fp8.cu`), not the reference harness.

## Restore

`git switch develop` (`d310269`, image `35c3eeadf58b`), `env -u TF_DS_MOE_FP8_WIDE PREPARE=0 restart`:
live on both Sparks, loaded 29.5 s, no `TF_DS_MOE_FP8_WIDE` in either container and no `moe fp8 shape`
line (the 35c3 image predates 0078), KV 1901/0, pool 2236416, arena 3053, `the ranks agreed`, self-check
`cos 0.999551/0.999671`, `toolcheck` OK, temp-0 smoke `DEPLOYMENT OK`, `.env`/`local.sh` sha256 unchanged.
Evidence `restore/boot.txt`, `restore/toolcheck.txt`, `restore/smoke.json`, `restore/selfcheck.txt`.
