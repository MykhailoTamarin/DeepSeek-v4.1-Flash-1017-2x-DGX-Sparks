# perf/mhc-prefill-fusion — staging branch

Branch: `perf/mhc-prefill-fusion`  
Base: `develop` @ `c3af0ab`  
Type: **kernel staging**, not yet an end-to-end performance branch  
Expected once integrated: 5–10% prefill (bit-exact target).

> **Status: STAGE 1 ONLY — do not run an A/B on this branch yet.**
> The reference kernel is copied and can be compiled, but it is not wired into the engine. This branch exists so the
> kernel build and layout work can be reviewed before the integration patch.

## Why this branch exists

The reference recipe fuses the prefill mHC path into `mhc_prefill_post_li` + `mhc_prefill_coef` (and a `mega` variant
for large T), bitwise against its stock TileLang path. It removes one 335.5 MB residual read per sublayer at T=8192
and measured ~5–10% prefill in their stack.

Our engine currently runs `hcMixPf` + `_hc_finish`/`finishSplit` in `tri_hc.zig`. The port is not a drop-in:

- Their `mega` kernel expects a packed RNE-TF32 `fnp` layout, `hc_scale`, `hc_base`, `post_mult`, `sk_repeat`,
  `rms_eps`, `hc_pre_eps`, `sk_eps`; our `fn_w` is f32 `[24, hc*d]`.
- Their `post_li` + `coef` path expects `mixes_p`/`sqr_p` from a prenorm GEMM; our `hcMixPf` computes mixes but the
  coefficient path differs.
- Our layout is `ch.h` [rows, 4, D] bf16, `ch.x` [rows, D] bf16, `ch.post` [rows, 4] f32, `ch.comb` [rows, 4, 4] f32,
  `ch.pre_in`/`ch.pre_out` [rows, 4] f32, `norm_w` [D] bf16, `out` [rows, D] bf16. The mapping must be checked
  against the reference kernel before it can be bit-exact.

## Stage 1 (this branch)

- `zig/mhc_prefill.cu`: reference kernel source from the sfxnz recipe (MIT), with attribution.
- `scripts/build-mhc-prefill.sh`: compiles the cubin inside the engine image:

```sh
IMAGE=<engine image> OUT=<folder> scripts/build-mhc-prefill.sh
```

It produces `$OUT/mhc_prefill.cubin`. This is a build-only test; it does not change serving.

Host check:

```sh
bash -n scripts/build-mhc-prefill.sh
```

## Stage 2 (next branch, not in this one)

1. Add a `mhc_prefill.zig` module that loads the cubin and launches the fused kernel for prompt chunks.
2. Pack `hc_attn`/`hc_ffn` `fn_w` into the kernel's `fnp` layout (or use the `post_li`+`coef` path and compute
   `mixes`/`sqr`).
3. Add `TF_DS_MHC_PREFILL_FUSED=1` and a cubin path; default off.
4. Self-check bitwise against the current `hcPrePf`/`_hc_finish` on real weights at T >= 25, including T=25/32/64/
   128/512/1024/8192.
5. A/B prefill 8K/32K/64K/128K; exact 44/44; validate/toolcheck/needle; no memguard/stall/pair-broken.
6. If any bit differs, disarm and keep the current path; do not promote.

## Stage 2 gates

- Bitwise equality against the current path on the real weights for every tested T.
- `exact.py` 44/44 identical.
- `validate.py`, `toolcheck.py`, `needle.py` pass.
- Prefill gain > run-to-run noise; decode/TTFT not regressed.
- No memguard kill, OOM, swap-out spike, stall or pair-broken event.
- If the kernel cannot be bit-exact, reject the port; do not accept a tolerance-based change for this path.

## Evidence

- Stage 1: the cubin build log and the cubin hash.
- Stage 2: `runs/perf/mhc-prefill-fusion/` JSONs and logs.

## Rollback

Stage 1 has no serving effect. Stage 2 must keep the current path as the default and the switch off; removing the
patch restores it.
