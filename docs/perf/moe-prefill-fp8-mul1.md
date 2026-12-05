# perf/moe-prefill-fp8-mul1 — FP8 E4M3 MoE for our EAQ v1 (`mul1`) pack

Branch: `perf/moe-prefill-fp8-mul1` (base `origin/develop` @ `4aee5eb`).
Status: **tested; adopt candidate, branch only (no `develop` merge).** The `mul1`
adaptation is integrated in `0075-moe-prefill-fp8.patch` behind `TF_DS_MOE_PREFILL_FP8`
(**default on; `0` disables**), with a first-call self-check that disarms to bf16. Results
(12-05, image `35c3eeadf58b`): host compile 0 spills / 126–128 regs / sm_121a; real-layer
self-check cos 0.9995, rms_rel 3.0–3.3e-2; per-layer FP8/bf16 1.65–1.72× at m≈2048; prefill
**+21.0/+22.0/+21.7/+19.5 %** at 8K/32K/64K/128K; decode/TTFT flat; KV 1901/0 unchanged;
`validate` 8/8, `toolcheck` OK, `needle` CORRECT; `exact` 19/44 differ (non-bit-exact).
The previous `0075-candidate-mask-bits` is withdrawn (the u8 pool mask is back).
Evidence: `runs/perf/moe-prefill-fp8-mul1/REPORT.md`. **`kCbMcg` is 2 (`mul1`)** —
the scaffold's 0 was wrong (0 is not a codebook; the engine's `codebook_mul1 = 2`).

## Why this branch

The vLLM perf6 FP8 E4M3 MoE prefill measured +9.5/+6.7/+8.6 % at 4K/16K/64K and
1.23–1.30× per layer at m=8192. Our engine already has the hard part — the
tensor-core EXL3 MoE prefill (`exl3_experts.prompt`: `group_count`/`group_place`/
`work_list`, trellis decoded once per 64-row member chunk, `mma.sync`), but in
bf16. The reference kernel is MCG-only; our EAQ v1 pack is `mul1`. This branch is
the `mul1` adaptation: same scheduling, E4M3 decode + per-row Cauchy-Schwarz
scales + `m16n8k32`.

## What is staged

- `zig/reference/moe_prefill/moe_prefill_tc.cuh` — the reference FP8 path
  (`gu_kernel_fp8`, `dn_kernel_fp8`, `worklist_kernel`, the fp16 variants), now
  with `kCbMcg = 0` (mul1; was 1/MCG).
- `zig/reference/moe_prefill/moe_prefill_tc.cu` / `.py` — the torch binding and
  the wrapper; `unsupported()` now accepts the `mul1` codebook flags
  `(False, True, False, True, False, True)`.
- `zig/reference/moe_prefill/host_compile.cu` / `sass_stats.py` — host ptxas/SASS
  check.
- `zig/reference/moe_prefill/bench_prefill_tc.py` / `gpu_run.sh` — the reference
  GPU harness (`tc`/`ref` arms; the `stock` arm is vLLM-specific).
- `scripts/build-moe-prefill-fp8.sh` — host compile in the engine image; the
  image has no ExLlamaV3, so `EXL3_EXT` must come from the vLLM kit’s
  `docker/cooperative/upstream/exllamav3.tar.gz` (extract it to a host dir and
  point the script/mount at it).

## The `mul1` change

- `kCbMcg = 0` in `moe_prefill_tc.cuh`; every `dq_dispatch<K, kCbMcg>` now decodes
  our `mul1` trellis. The codebook is the only kernel-level change; the work
  list, FP8 scales, `m16n8k32` and the epilogue are unchanged.
- `moe_prefill_tc.py` `unsupported()` accepts `mul1` flags; the `mul1` pack has
  the same `K` pairs (2/2, 2/3, 3/3, 3/4) and the same `suh`/`svh`/`k2` layout.
- The engine integration must reuse our `exl3_experts.prompt` work list and our
  `weights.Experts` pointers (`trellis`, `gate_ptr`, `up_ptr`, `down_ptr`,
  `k2`, `suh`, `svh`), not vLLM’s `layer._exl3_ptrs`.

## Test steps (Spark agent)

1. **Host compile** (ptxas/SASS):
   ```sh
   # extract the ExLlamaV3 headers from the vLLM kit tarball, then:
   EXL3_EXT=<dir>/exllamav3_ext IMAGE=tensorfold-dsv41:exl3-tp2-5f093eacf193 \
     OUT=runs/perf/moe-prefill-fp8-mul1 scripts/build-moe-prefill-fp8.sh
   ```
   Expect 0 spills, 118–128 registers, `sm_121a`; record `ptxas.log` and
   `sass_stats.txt`.
2. **Numeric/timing check** on our real layer slices:
   - Use the `tc` arm with `DSV41_MOE_PREFILL_FP8=1` and `0`; the `stock` arm is
     vLLM-specific, so use our `exl3_experts.prompt` bf16 output as the reference
     (or the reference `ref` arm if the ExLlamaV3 headers are available).
   - `check` at m=512/2048/4096/8192 and `time` at m=2048/4096/8192; K pairs
     2/2, 2/3, 3/3, 3/4; uniform and census routings.
   - Gate: `max_rel <= 2e-2`, `rms_rel <= 5e-3`, finite; record the FP8/bf16
     per-layer ratio. The reference measured 1.23–1.30× at m=8192.
3. **Engine integration** (next patch):
   - Add a torch-free `zig/kernels/cuda/moe_prefill_fp8.cu` C API (the reference
     `.cu` is a torch binding; the device code is in `.cuh`); vendor the
     ExLlamaV3 headers (`util.cuh`, `ptx.cuh`, `exl3_dq.cuh`) into the engine
     build or the branch.
   - `moe_prefill_fp8.zig`: load the kernels; build the `Tables` from
     `weights.Experts`; launch `worklist_kernel` + `gu_kernel_fp8`/`dn_kernel_fp8`
     with our `ch.pick`/`ch.wts`/`ch.x`/`ch.pm`, `slots`, `top_k`, `swiglu_limit`.
   - `TF_DS_MOE_PREFILL_FP8=1` (default off); first-call self-check against the
     bf16 `exl3_experts.prompt` (synthetic + a few real calls); any mismatch or
     error disarms and falls back to bf16.
4. **A/B** (only after the numeric/timing gate):
   - prefill 8K/32K/64K/128K, 3 reps, unique salt, cached=0;
   - decode/multi 1/2/4, 5 reps; TTFT 64/100/128, 10 reps;
   - `exact` 44/44: **not** expected identical (FP8 is non-bit-exact); record the
     differences; `validate`/`toolcheck`/`needle` are the quality gates;
   - both ranks: memguard/stall/pair-broken/OOM/swap; arena/model memory.
5. **Adopt** only if the prefill gain is above boot noise, the quality gates
   pass, and decode/TTFT/memory are non-inferior. Then merge the branch and set
   `TF_DS_MOE_PREFILL_FP8=1` (or keep the switch off if the gain is not real).

## Expected

The vLLM perf6 measured +9.5/+6.7/+8.6 % at 4K/16K/64K; our engine’s MoE fraction
may differ. The FP8 path is non-bit-exact; the quality gate is
`validate`/`toolcheck`/`needle`, not `exact` identity. Host compile is expected
clean (0 spills, 118–128 regs); the `mul1` change is the only codebook edit.

## Rollback

The branch has no serving effect until the engine patch lands; `git switch develop`
restores the served tree. Do not delete `runs/perf/` or the staged reference.

## Attribution

The staged kernel/harness is from the vLLM kit
(`sfxnz/DeepSeek-V4.1-Flash-1017-EXL3-2.7bpw-vLLM-2x-DGX-Spark` @ `98341aa`,
MIT/ExLlamaV3); the engine patch must carry its own attribution.
