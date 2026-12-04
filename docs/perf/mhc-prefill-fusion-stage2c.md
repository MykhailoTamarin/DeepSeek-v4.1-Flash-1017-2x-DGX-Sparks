# perf/mhc-prefill-fusion-stage2c — split-path integration (DGX Spark)

Branch: `perf/mhc-prefill-fusion-stage2c` (base `origin/develop` @ `4aee5eb`).
Status: **integration implemented** (`0079-mhc-prefill-split-fused.patch`); the switch is
`TF_DS_MHC_PREFILL_FUSED=1`, default off (`hcPrePf` stays the path). The exact gate decides
whether it is kept; the integration is only worth an A/B after `tools/exact.py` is 44/44.

## What is staged

- `zig/mhc_prefill.cu` — the reference fused kernels (`post_li`, `coef`, `mega`, `li_mega`),
  now also carrying the ported `gemm_pk` (`mhc_prefill_gemm_t8/t16/t24/t32`, grid
  `(3, 16, ceil(T/32))`, block 32, the reference `smem_bytes`).
- `zig/patches/0078-mhc-prefill-stage2.patch` — `mhc_prefill.zig` loader, `packFn`, `mega`/`liMega`.
- `zig/patches/0079-mhc-prefill-split-fused.patch` — the integration (below).
- `zig/reference/mhc_det/` — the reference `mhc_det.cu`/`.py`/`_rt.py` and `mhc_check.py`
  (source `sfxnz/DeepSeek-V4.1-Flash-1017-EXL3-2.7bpw-vLLM-2x-DGX-Spark` @ `98341aa`; MIT/ExLlamaV3).

## Integration (0079)

- Engine kernel `zig/kernels/cuda/mhc_prefill.cu` (new): the reference file above, embedded as
  `cuda.kernels.mhc_prefill`. `gemm_pk` tiles a prefill chunk in `blockIdx.z` (32 rows a CTA) and
  keeps the reference arithmetic per tile; output strides stay the chunk's `T`, so `mixes
  [16, T, 24]` / `sqr [16, T]` are the reference layouts.
- `mhc_prefill.zig`: `postLi` (grid T, 256), `gemmPk` (grid (3,16,z), 32, `smemBytes`),
  `coef` (grid T, 32), and `smemBytes`.
- Weights: `Layer.fnp_attn`/`fnp_ffn`, packed once at load from the host `hc_attn_fn`/`hc_ffn_fn`
  `[24, 20480]` f32 with `packFn` (1,228,800 B a layer, ~150 MB for the 61 layers). `packFn` was
  byte-identical to `mhc_det.pack_fn` on the real weights in stage 2b.
- `prompt.zig`: `Engine.mpf`, `Chunk.mixes [16, cap, 24]` / `Chunk.sqr [16, cap]` (~6.6 MB), and
  `fusedPre`: `post_li` (`comb_prev`/`post_prev`/`resid_prev` = `ch.comb`/`ch.post`/`ch.h`,
  `xin` = `ch.x`, `pre_mix_in` = `ch.pre`/`ch.pre_a`, `norm_w` = the layer norm, `resid_out` =
  `ch.h_alt`, `layer_input` = `ch.x`) -> `gemm_pk` on `ch.h_alt` -> `coef` (`post`/`comb`/`pre`).
  The first (unposted) sublayer still takes `hcPre`.

## Bitwise status (measured 12-05)

- The reference split path (`post_li` + `coef`) is bitwise to the reference `gemm_pk` composition at
  T = 25/32/64/128/512/1024/8192 (`mhc_check.py`: `post_li_all_bitwise`, `coef_all_bitwise` true;
  `mega`/`li_mega` false, as in stage 2b).
- The ported `gemm_pk` is bitwise to the reference `gemm_pk` (chunked at its 32-row cap) on
  `mixes [16,T,24]` and `sqr [16,T]` at T = 24/25/32/64/128/512/1024/8192 (gemm_check: all true).
- The engine's prompt path is not the reference GEMM: `hcPrePf` computes `_hc_mix_pf`'s **40**
  fixed K blocks (`HC_BLOCKS=40`) and `_hc_finish`, while this split path sums the reference's
  **16** splits. The end-to-end `exact` gate (`OFF` vs `ON`, same image) is the decider; a
  mismatch is not a numerical accident and must disarm the switch.

## Test steps (12-05 round)

1. `PREPARE=1 ./start.sh restart` on the branch (switch unset): boot OFF, `exact` record.
2. `TF_DS_MHC_PREFILL_FUSED=1 ./start.sh restart`: boot ON, `exact --like` the OFF record.
   **44/44 identical** is the gate; on any difference, disarm (unset the switch), report the first
   differences, and do not A/B.
3. Only after 44/44: cold prefill 8K/32K/64K/128K (3 reps, unique salt), decode/multi 1/2/4 (5),
   TTFT 64/100/128 (10), `validate`/`toolcheck`/`needle`, both ranks' memory and logs.
4. Restore `develop` (`PREPARE=0 ./start.sh restart`), confirm `5f093eacf193`.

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
