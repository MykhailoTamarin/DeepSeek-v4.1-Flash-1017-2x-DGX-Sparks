# Phase A — FP8 E4M3 dense MLA projections (TF_DS_LINEAR_FP8)

Branch `perf/next-levers-2`. Plan: `docs/perf/next-levers-2.md` §Phase A; `docs/perf/fp8-dense-exl3.md`;
`runs/perf/fp8-dense-exl3/REPORT.md` (the preflight: no FP8 dense path existed).

## What was built

`0079-linear-fp8.patch` (new, default **off**; `TF_DS_LINEAR_FP8=1` turns it on, both ranks, per boot):

- `zig/kernels/cuda/dense_fp8.cu`: `tf_dense_fp8_gemm_<bits>` (1..5) is a 128-row x 128-column output tile on
  E4M3 tensor cores (`mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32`), 3-stage k64 `cp.async`, 8 warps,
  2 CTAs/SM, smem 34,832 B at bits=1 (§ below). The B operand is the EXL3 `mul1` trellis decoded in place by the
  same `dq_dispatch`/`pack_fragb_e4m3` the routed-MoE FP8 kernel uses (no fp16 `unpack` pass); the epilogue is
  the AOT `_gemm`'s arithmetic: `had_ff_post` (128-point Hadamard, 1/sqrt(128), per-column `svh`) then the
  per-row input scale `sa[m]`.
- `tf_dense_fp8_quant`: `xh` fp16 rows -> E4M3 with one scale a row (`max|xh|/448`), plain row-major.
- `tf_dense_fp8_compare`: the first-call self-check (`max_rel`, `rms_rel`, non-finite, `cos`, fp32 or bf16).
- `zig/src/families/dsv41/exl3_prefill.zig`: `matmul` branches on the switch (after `rotIn`, which the bf16 path
  needs too); the first two calls keep the served path's output and compare it with the FP8 output
  (`cos >= 0.996`, `rms <= 0.08`), any non-finite value, tolerance failure or launch error disarms to bf16 for
  the process and logs `dsv41: linear fp8 self-check ok` / `DISABLED ->`. Only the five MLA projections
  (`wq_a`, `wkv`, `wq_b`, `wo_a`, `wo_b`); `mix_*` are out of scope (Phase B of the earlier plan).
- `zig/src/families/dsv41/prompt.zig`: the FP8 workspace (`xq` cap*max_k bytes, `sa` cap f32), its own arena
  takes (allocated only when the switch is on).
- `zig/build/cuda.zig` + `zig/src/cuda/kernels.zig`: the new fatbin.

Host compile (`nvcc -arch=sm_121a -Xptxas -v`): 0 spills, 125-126 registers, 8 warps/2 CTAs launch bounds;
`zig build test` compiles (the same 2 environment-only failures as the tree), `bash -n start.sh scripts/*.sh` OK.

## Config

Image built from this branch's patch series (tag in the results below). `.env` sha256
`7afb273d…` and `scripts/local.sh` sha256 `2da6768c…` unchanged; the switch is a per-boot environment
variable only. Serve restored to `35c3eeadf58b` after the phase.

## Kernel bring-up (three builds, 12-06)

| Build | Symptom | Cause / fix |
|---|---|---|
| `9ee27c790bca` | first >128-row prompt: `cuStreamSynchronize: CUDA_ERROR_ILLEGAL_ADDRESS`, self-check disarmed (`CudaFailed`), both ranks | the self-check passed `dt` (1 = fp32, 0 = bf16) to `tf_dense_fp8_compare`, whose flag meant the opposite: a bf16 output was read as fp32, i.e. 2x past the buffer. Fixed: the compare takes `is_f32` (same meaning as the GEMM's `out_f32`). |
| `e532333b0342` | no crash; self-check ran and failed with `max_rel=6.1e-2 rms=1.006 cos=0.226` | the A operand was stored in natural column order; `m16n8k32`'s A fragment needs the `perm_a_16` k-order the FP8 MoE path writes its rotated inputs in (gu's `had_hf_pre_fp8_fixed`). Fixed: the quantizer now writes one warp a row, 4 columns a lane, `perm_a_16(v, lane)` per 128-column block. |
| final | `runs/perf/next-levers-2/phase-a/harness/` (below) | | |

The third and last bring-up bug was the **B-fragment pairing**: `dq_dispatch` returns the two n8 halves of one 16x16 trellis tile,
so an `m16n8k32` operand's two registers are the two *k16 halves* of one n8 column — `(d0_0, d1_0)` in the kernel's names —
not the two n8 halves of one k16. A standalone harness (`test_dense2.cu`, kept in `harness/`) loads the kit's own
`linear.cubin`, decodes the trellis with the served `unpack_kernelILi<k2>ELi2E`, and compares the dense kernel with a plain
reference GEMM + a natural-order WHT:

| variant | cos | rms_rel |
|---|---:|---:|
| natural A + dn pairing | 0.125 | 1.32 |
| `perm_a_16` A + dn pairing | 0.499 | 1.00 |
| natural A + k16 pairing | 0.250 | 1.22 |
| **`perm_a_16` A + k16 pairing** | **0.9993** | **0.037** |

bits 2, 5 and 6 all give cos 0.99932 / rms 0.037 on random trellis data — the E4M3 floor. A constant-trellis run (a
constant weight matrix) gives cos 0.9997, which is what isolated the A/H/epilogue parts from B.

The real dense trellises are **not 1 bit**: the rank cache index shows `w16` 96 (layer 0, k2=12), 80 (layers 1-39 /
engram at some layers, k2=10) and 64 (DSpark `mtp.*`, some engram, k2=8) — 4-6 bits a value, `bits = k2/2`. The kernel
is instantiated for bits 1-6 (`dq_dispatch<bits, mul1>`), so the layer-0 outlier runs too.

## A/B on one image — `19456b52ec91` (0079 in the series, switch per boot)

Both arms: same image, spill 64, NCCL bundle, `PROMPT_ALIAS=1`, FP8 MoE on, salt per boot, `cached=0` on all 12
prefill runs, 2,190/2,184 MHz. The control is a restart of the same image with `TF_DS_LINEAR_FP8=0` (a tree without
`0079` derives a different image, so the off arm is the same binaries with the switch off). The first control attempt
reused the ON arm's salt and read the disk prompt cache (32K 0.6 s) — discarded; `off3b` is a fresh salt.

| prefill (tok/s) | OFF `19456b52ec91` | ON `TF_DS_LINEAR_FP8=1` | delta |
|---|---:|---:|---:|
| 8K | 2,687.7 | 2,881.9 | **+7.2 %** |
| 32K | 2,917.7 | 3,078.0 | **+5.5 %** |
| 64K | 2,943.3 | 3,050.1 | **+3.6 %** |
| 128K | 2,688.2 | 2,754.3 | **+2.5 %** |

(3 reps each; the ON reps 2885/2874/2882, 3080/2968/3078, 3048/3098/3050, 2779/2729/2754 — no cold first rep on
either arm. TTFT 8K/32K/64K/128K 2.73/10.20/20.59/45.59 s vs 2.92/10.77/21.34/46.69 s.)

| decode / multi (tok/s) | OFF | ON |
|---|---:|---:|
| C1 | 59.3 | 58.8 |
| m1 | 59.9 | 60.2 |
| m2 | 85.1 | 87.0 |
| m4 | 118.9 | 117.5 |

TTFT 64/100/128 tokens (ms, 10 reps): OFF 207/240/257, ON 197/237/231 — non-inferior (the 128-token point is ~128
rows, so it can take the dense path). Decode/multi are within the arm-to-arm noise (the path is prompt-only).

## Gates (ON arm)

- self-check on **both** ranks: `cos=0.999846 rms_rel=1.755e-2 max_rel=9.694e-4` (gate 0.996/0.08), first call
  `m=449 K=5120 N=1280` (layer 0, k2=12); armed, no disarm.
- `toolcheck.py` OK; `validate.py` **8/8 passed** (video skipped: no PyAV on the host); `needle.py` **194,871 tok
  CORRECT**, prefill 71.8 s (the `35c3eeadf58b` baseline was 74.6 s).
- boot: KV **1901 MiB display / 0 host**, pool **2236416**, arena **3073 MiB** (the `xq` 20 MiB + `sa` 16 KiB are
  only allocated when the switch is on), `the ranks agreed`, loaded 32.9 s; MemAvailable 10.2/11.2 GiB after the load.
- no `memguard`, `stall`, `pair-broken`, OOM or swap in either arm; 0 request errors in every bench.
- `exact.py` not run: FP8 is not bit-exact by design (the `0075` MoE arm recorded 19/44 differing).

## Verdict

**Adopted on this branch** (`0079`, default off; `TF_DS_LINEAR_FP8=1` per boot). +2.5–7.2 % cold prefill on the same
image, decode/TTFT non-inferior, quality gates pass, self-check well inside the FP8 band. The gain is larger at
8K/32K (the projections are a bigger share of the smaller pass and the kernel's decode/tile ratio is better) and
smaller at 128K (+2.5 %, ~1.2x on the projections there, ~15-16 % of the pass). `mix_*` is out of scope (Phase B).

The live serve was restored to `35c3eeadf58b` (`develop d310269`, no `0079`) after the phase (rebuild was needed:
`prepare.sh` re-derived the image, layers cached ~6 min + worker load). Verified: `/v1/models` 1,048,576, KV 1901/0,
pool 2236416, arena 3053, `the ranks agreed`, loaded 35.7 s, temp-0 `DEPLOYMENT OK`, temp-0.7 reply, `toolcheck` OK,
`TF_DS_LINEAR_FP8` absent in both containers, `.env` `7afb273d…` / `scripts/local.sh` `2da6768c…` unchanged.

## Commands (the run)

```bash
PREPARE=1 ./start.sh restart                      # build the branch image (0079) on both Sparks
TF_DS_LINEAR_FP8=1 ./start.sh restart             # ON arm (per-boot env, both ranks)
TF_DS_LINEAR_FP8=0 ./start.sh restart             # OFF control, same image
PORT=8888 MODEL=deepseek-v4.1-flash python3 -I tools/bench.py --suite prefill \
  --prefill-sizes 8192,32768,65536,131072 --reps 3 --salt <salt> --health --metrics --out <json>
PORT=8888 MODEL=deepseek-v4.1-flash python3 -I tools/bench.py --suite decode,multi \
  --decode-tokens 256 --streams 1,2,4 --reps 5 --salt <salt> --out <json>
PORT=8888 MODEL=deepseek-v4.1-flash python3 -I tools/bench.py --suite prefill \
  --prefill-sizes 64,100,128 --reps 10 --salt <salt> --out <json>
PORT=8888 MODEL=deepseek-v4.1-flash python3 tools/toolcheck.py
python3 tools/validate.py http://127.0.0.1:8888 --model deepseek-v4.1-flash --save <json>
PORT=8888 MODEL=deepseek-v4.1-flash python3 tools/needle.py nl2-on
```
