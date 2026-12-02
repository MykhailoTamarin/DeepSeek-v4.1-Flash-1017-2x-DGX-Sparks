# Spark agent prompt — mHC stage 2a

Use this prompt on the DGX Spark head. Do not run it from the Raspberry Pi.

---

You are validating `perf/mhc-prefill-fusion-stage2` (commit `e9a9887`) against `develop` `12341e0`.

This is **stage 2a only**: the fused mHC kernel is not integrated into the engine. Do not run a prefill A/B and do not
replace the live serve. The branch adds a cubin loader/launcher and a host-side `fn_w` → `fnp` packer.

## Tasks

1. Build the stage-2a image with `0078-mhc-prefill-stage2.patch`; confirm `mhc_prefill.zig` compiles in the image.
2. Build the reference cubin if it is not already present:
   `IMAGE=<engine image> OUT=<folder> scripts/build-mhc-prefill.sh` (from `perf/mhc-prefill-fusion`).
   Expected sha256 from the earlier build:
   `fb64e00f8bcf64a35ed6245f1a50ac6dc856a5ebd74875357a9415f4b9846e99` (236,384 bytes).
3. Compare the branch's `packFn` against the reference `mhc_det.pack_fn` on at least one real
   `hc_attn[0]` and `hc_ffn[0]` (`fn_w` [24, 20480] f32):
   - same byte length;
   - byte-for-byte equality;
   - report the first differing offset if any.
4. Load the cubin with `mhc_prefill.Kernels.load` and resolve all four kernels:
   `mhc_prefill_mega`, `mhc_prefill_li_mega`, `mhc_prefill_post_li`, `mhc_prefill_coef`.
5. Do **not** run a performance A/B. The fused path is not wired in yet.

## Host-side check on the Pi (already done)

`zig build test` on the patched engine: 431/434 pass; the 3 failures are pre-existing spill/RDMA environment failures.
The `packFn` zero/one-value tests pass. `0078` applies cleanly after `0074`.

## Evidence to return

- Stage-2a image ID and build result.
- Cubin sha256/size and the four resolved kernel names.
- The real `fn_w` packing comparison: length, byte equality, first differing offset.
- Any compile/loader error.
- Verdict: stage 2a ready / blocked, with the exact error.

## Next

Stage 2b is a separate branch: wire the fused path behind `TF_DS_MHC_PREFILL_FUSED` (default off), map the engine
buffers, run the current `hcPrePf` and fused path on the same inputs, compare every output bit, and only then A/B.
Any differing bit = disarm and keep the current path.
