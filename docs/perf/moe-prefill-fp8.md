# perf/moe-prefill-fp8 — reference kernel scaffold (DGX Spark)

Branch: `perf/moe-prefill-fp8` (base `develop`).
Status: **kernel scaffold — NOT a serve A/B.** The engine still runs the bf16
`exl3_experts.prompt` path. This branch stages the vLLM kit's FP8 E4M3 MoE
prefill kernels and a host-compile check so the Spark agent can validate the
numeric/timing case before writing the TensorFold patch.

## What is staged

Reference source: `sfxnz/DeepSeek-V4.1-Flash-1017-EXL3-2.7bpw-vLLM-2x-DGX-Spark`
@ `98341aa` (`e22-perf7`), files `docker/patch/moe_prefill_tc.{cuh,cu,py}` and
`kernel_study/moe_prefill/{host_compile.cu,sass_stats.py,bench_prefill_tc.py,gpu_run.sh}`.
The kernel is MIT/ExLlamaV3-derived; it is reference-only here, not linked into
the engine.

- `zig/reference/moe_prefill/moe_prefill_tc.cuh` — the v4 FP8 E4M3 path:
  `gu_kernel_fp8` (fused gate+up, 3-stage k64 cp.async, per-row Cauchy-Schwarz
  L2 scale, `mma.sync m16n8k32.e4m3`), `dn_kernel_fp8` (128 rows, 3-stage k64,
  per-k128 scales), the trellis decode to E4M3 (`cvt.rn.satfinite.e4m3x2.f16x2`),
  and the fp16 variants (`DSV41_MOE_PREFILL_FP8=0`).
- `zig/reference/moe_prefill/moe_prefill_tc.cu` / `.py` — the torch binding and
  the JIT/self-check wrapper.
- `zig/reference/moe_prefill/host_compile.cu` / `sass_stats.py` — the host-only
  ptxas/SASS check (no torch).
- `scripts/build-moe-prefill-fp8.sh` — runs the host compile inside the engine
  image with the image's ExLlamaV3 headers.

## Port map to our engine

Our `exl3_experts.prompt` already has the hard part:
- `group_count` / `group_place` / `work_list` sort rows by expert on the device;
- the `mma` kernel decodes each EXL3 trellis tile once per 64-row member chunk
  and runs `m16n8k16` bf16;
- the `down` kernel and `down_combine` write the fp32 partial.

The FP8 port changes the dtype, not the scheduling:
1. Decode the trellis to E4M3 with per-row Cauchy-Schwarz scales (reference:
   `gu_kernel_fp8` / `dn_kernel_fp8`).
2. Quantize the rotated input to E4M3 per k128 block.
3. Run `m16n8k32.e4m3` MMA instead of `m16n8k16.bf16`.
4. Keep the existing work list and the `down_combine` fp32 output; the FP8 path
   is a variant of `experts.cu` (v19), not a new engine path.

Our pack is EXL3 2.9 bpw (EAQ v1); the reference is 2.7 bpw MCG. The trellis
family and codebook layout are the same; the K allocation differs. The port
must read our `weights.Experts`/`exl3_experts` layout, not the vLLM pointer
tables.

## Test steps (Spark agent)

1. Host compile (ptxas resource check):
   ```sh
   IMAGE=tensorfold-dsv41:exl3-tp2-5f093eacf193 OUT=runs/perf/moe-prefill-fp8 \
     scripts/build-moe-prefill-fp8.sh
   ```
   Expect 0 spills, 118-127 registers, `sm_121a`; record
   `runs/perf/moe-prefill-fp8/ptxas.log` and `sass_stats.txt`.
2. GPU numeric/timing (reference harness, adapted):
   - The reference `bench_prefill_tc.py` `stock` arm uses `vllm_exl3`, which our
     image does not have; use the `tc` and `ref` arms only.
   - Its `ROOT`/`sys.path` points at `docker/patch`; point it at
     `zig/reference/moe_prefill` for this branch.
   - Run `tc` with `DSV41_MOE_PREFILL_FP8=1` and `0` on our pack's real layer
     slices; `check` at m=512/2048/4096/8192 and `time` at m=2048/4096/8192.
   - Gate: `max_rel <= 1e-2`, `rms_rel <= max(1.05 × fp16 tc's, 2e-4)`, finite,
     A2 rms <= 2e-3; the fp16 `tc` arm is the baseline where the vLLM `stock`
     arm is unavailable.
   - Record per-layer ms and the FP8/fp16 ratio. The reference perf6 measured
     1.23-1.30× per layer at m=8192; our engine's MoE fraction may differ.
3. Do **not** boot the serve with an FP8 path before step 2 passes. The engine
   patch (`TF_DS_MOE_PREFILL_FP8`, default off) and the boot self-check are the
   next branch.

## Gates

- Host compile: 0 spills; registers in the expected range; `sm_121a`.
- Numeric: `max_rel <= 1e-2`, `rms_rel` within the fp16 baseline's band; finite
  outputs; the A2 intermediate within 2e-3.
- Timing: a real FP8/fp16 gain; if it is within noise, reject.
- Engine A/B (next branch): prefill gain > boot noise; decode/TTFT not
  regressed; `exact` differences recorded; `validate`/`toolcheck`/`needle`
  pass; no memguard/stall/pair-broken/OOM/swap.

## Expected

perf6 measured +9.5/+6.7/+8.6 % at 4K/16K/64K and 1.23-1.30× per layer at
m=8192. That is the reference; the TensorFold gain is **unverified** until the
port and the A/B run.

## Rollback

The branch has no serving effect; `git switch develop` restores the served
tree. The reference files and `runs/perf/moe-prefill-fp8/` are evidence; do not
delete them.

## Attribution

The staged kernel and harness are from the vLLM kit above (MIT/ExLlamaV3;
see `zig/reference/moe_prefill/moe_prefill_tc.cuh` and `.py` headers). They are
reference-only; the engine patch must carry its own attribution.
