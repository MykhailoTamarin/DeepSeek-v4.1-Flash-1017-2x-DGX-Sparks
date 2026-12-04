# perf/mhc-prefill-fusion-stage2c — split-path integration scaffold (DGX Spark)

Branch: `perf/mhc-prefill-fusion-stage2c` (base `origin/develop` @ `4aee5eb`).
Status: **integration scaffold — NOT serve-wired.** The stage-2b round proved the
**split path** (`post_li` + `coef`, with the reference `gemm_pk` prenorm GEMM) is
bitwise at T = 25…8192; the one-pass `mega`/`li_mega` are not. This branch stages
the reference and the exact wiring plan; the Spark agent finishes the engine
integration and runs the bitwise gate before any A/B.

## What is staged

- `zig/mhc_prefill.cu` — the fused reference kernels (`mhc_prefill_post_li`,
  `mhc_prefill_coef`, `mhc_prefill_mega`, `mhc_prefill_li_mega`).
- `zig/patches/0078-mhc-prefill-stage2.patch` — `mhc_prefill.zig`: cubin loader,
  `mega`/`liMega` launchers, `packFn` (byte-identical to `mhc_det.pack_fn` on
  real `hc_attn[0]`/`hc_ffn[0]`, verified 12-05).
- `zig/reference/mhc_det/` — the reference `mhc_det.cu` / `mhc_det.py` /
  `mhc_det_rt.py` and the stage-2b `mhc_check.py` harness (source:
  `sfxnz/DeepSeek-V4.1-Flash-1017-EXL3-2.7bpw-vLLM-2x-DGX-Spark` @ `98341aa`,
  MIT/ExLlamaV3; reference-only).
- `docs/perf/mhc-prefill-fusion.md`, `...-stage2.md`, `...-stage2b.md`.

## The integration gap

The split path is bitwise **with the reference `gemm_pk`**:
`post_li` (post + layer_input) → `gemm_pk` on the new residual with the packed
`fnp` → `coef` (post_mix / comb_mix / pre_mix_out). Our engine’s current
`hcPrePf` uses `_hc_mix_pf` (a 40-block prenorm GEMM) and `_hc_finish`; that is
not the reference `gemm_pk` layout. The missing piece is the `gemm_pk` kernel
(`mixes` [16, T, 24] f32, `sqr` [16, T] f32; grid (3, 16), block 32,
`smem_bytes(t, k)`), which is in `zig/reference/mhc_det/mhc_det.cu`.

## Integration steps (next patch)

1. Port the `gemm_pk` kernels from `mhc_det.cu` into the mHC cubin (a second
   `.cu` compiled with `zig/mhc_prefill.cu`, or appended to it); add a `gemmPk`
   launcher to `mhc_prefill.zig` with the reference’s grid, block, smem and
   argument order (`x`, `fnp`, `mixes`, `sqr`, `T`, `K`).
2. Add `postLi` and `coef` launchers (the reference signatures; the stage-2a
   `Kernels` already resolves the functions):
   - `postLi`: grid (T), block 256; `comb_prev`, `post_prev`, `resid_prev`,
     `xin`, `pre_mix_in`, `norm_w`, `resid_out`, `layer_input`, `norm_eps`.
   - `coef`: grid (T), block 32; `mixes`, `sqr`, `hc_scale`, `hc_base`,
     `post_mix`, `comb_mix`, `pre_mix_out`, `T`, `n_splits`, `rms_numel`,
     `rms_eps`, `hc_pre_eps`, `sk_eps`, `post_mult`, `sk_repeat`.
3. Pack `fnp` once per layer at load: add `fnp_attn`/`fnp_ffn` to
   `weights.Layer`; read the host `fn_w` [24, 20480] f32, call
   `mhc_prefill.packFn` (`packedLen` = 1,228,800 B), upload to the device.
   `packFn` is already byte-identical to `mhc_det.pack_fn`.
4. Add `TF_DS_MHC_PREFILL_FUSED=1` (default off). Add `Chunk` buffers
   `mixes` [16, cap, 24] f32 and `sqr` [16, cap] f32 (~6.6 MB). The fused path:
   `post_li` (`comb_prev` = `ch.comb`, `post_prev` = `ch.post`, `resid_prev` =
   `ch.h`, `xin` = `ch.x`, `pre_mix_in` = `ch.pre`, `norm_w` = the layer norm,
   `resid_out` = `ch.h_alt`, `layer_input` = `ch.x`) → `gemm_pk` on `ch.h_alt`
   with `fnp` → `coef` (`post_out` = `ch.post`, `comb_out` = `ch.comb`,
   `pre_out` = `ch.pre_a`/`ch.pre_f`). Keep `hcPrePf` as the default path.
5. Bitwise gate: with the switch on, the fused path must equal the current
   `hcPrePf`/`_hc_finish` on the same inputs at T = 25, 32, 64, 128, 512, 1024,
   8192; and `tools/exact.py` must be **44/44 identical**. Any differing bit =
   disarm and keep the current path. Do not use `mega`/`li_mega`: they are not
   bitwise (residual bitwise; coefficients 2–3e-6 rms_rel; `layer_input`
   ≤5.3e-5).
6. Only after the bitwise gate, A/B the switch ON vs OFF on the same image:
   prefill 8K/32K/64K/128K, 3 reps, salt `perf-1205`; decode/multi 1/2/4, 5
   reps; TTFT 64/100/128, 10 reps; `exact` 44/44; `validate`, `toolcheck`,
   `needle`; both ranks: memguard/stall/pair-broken/OOM/swap.

## Test steps for the Spark agent

1. `git fetch origin perf/mhc-prefill-fusion-stage2c`; switch; read this doc.
2. Build the cubin (stage 1) and the image (`PREPARE=1 ./start.sh restart`).
   The branch’s serve is unchanged until the integration patch lands.
3. Run the stage-2b `mhc_check.py` harness (adapt `/work/ref` and the cubin
   path) to confirm the split path is still bitwise on this tree.
4. Implement steps 1–5; build; boot with `TF_DS_MHC_PREFILL_FUSED=1`; run
   `exact` 44/44. If it is not identical, disarm and report; do not A/B.
5. If `exact` 44/44 passes, run the A/B in step 6 and report per AGENTS §5.

## Expected

The vLLM perf5 bundle (BF16 MoE out + fused mHC + short-prompt graph) measured
+4.9/+6.2/+8.4 % at 4K/16K/64K; the mHC split alone is unmeasured. The split is
less fused than `mega`, so the gain may be smaller. Treat any prefill number as
**not measured** until the bitwise gate passes.

## Rollback

`git switch develop`; the branch has no serving effect until the integration
patch is added. Do not delete `runs/perf/` or the staged reference.

## Attribution

The staged reference (`zig/reference/mhc_det/`) and `zig/mhc_prefill.cu` are from
the vLLM kit above (MIT/ExLlamaV3); the engine patch must carry its own
attribution.
