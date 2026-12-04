# perf/mhc-prefill-fusion-stage2b — correctness harness (DGX Spark)

Branch: `perf/mhc-prefill-fusion-stage2b` (base `develop`).
Status: **correctness harness only — do NOT run a serve A/B yet.** The stage-2a
patch (`0078`) adds the cubin loader/launcher and the host `fnp` packer; the
serve still runs `hcPrePf`. Stage 2b (switch, buffers, bitwise check against
`hcPrePf`, then A/B) is the next branch.

## What is in the branch

- `zig/mhc_prefill.cu` — the reference fused mHC prefill kernel (MIT, ported
  from the vLLM kit; `mhc_prefill_post_li`, `mhc_prefill_coef`,
  `mhc_prefill_mega`, `mhc_prefill_li_mega`). It fuses the post + layer-input
  RMSNorm + TF32 prenorm GEMM + Sinkhorn; the reference claims bitwise
  equality with vLLM's `mhc_det`.
- `scripts/build-mhc-prefill.sh` — builds `mhc_prefill.cubin` with the image's
  nvcc (CUDA 13.3, `sm_121`).
- `zig/patches/0078-mhc-prefill-stage2.patch` — adds `mhc_prefill.zig` (loads
  the cubin, resolves `mhc_prefill_mega`/`li_mega`/`post_li`/`coef`, and packs
  `fn_w [24, K] f32` into the stage-major RNE-TF32 `fnp` layout).
- `docs/perf/mhc-prefill-fusion.md`, `docs/perf/mhc-prefill-fusion-stage2.md`.

No serving behavior changes. `hcPrePf` remains the only path; there is no
switch, no buffers, no self-check wired in yet.

## Test steps (Spark agent)

Use the `spark-testing` skill; read `docs/perf/mhc-prefill-fusion-stage2.md`
first. Do not change the live serve.

1. Build the cubin (on the head, in the serving image):
   ```sh
   IMAGE=tensorfold-dsv41:exl3-tp2-5f093eacf193 OUT=runs/perf/mhc-prefill-fusion-stage2b \
     scripts/build-mhc-prefill.sh
   ```
   Expect `mhc_prefill.cubin`, sha256 `fb64e00f…b9846e99`, 236,384 bytes, ELF
   `sm_121`, kernels `mhc_prefill_li_mega`, `mhc_prefill_mega`,
   `mhc_prefill_post_li`, `mhc_prefill_coef`.
2. Build the stage-2a image (the `0078` patch changes `zig/`):
   ```sh
   setsid nohup env PREPARE=1 ./start.sh restart > /tmp/opencode/mhc-stage2b-build.log 2>&1 < /dev/null &
   ```
   The serve behavior is unchanged (`hcPrePf`); the image hash changes.
3. Host tests: `zig build test` on the engine worktree. The stage-2a doc
   reports 431/434 (same 3 pre-existing spill/RDMA environment failures). If
   the `decodeLaunches` 9-vs-10 argument error appears, apply the one-line
   test fix from `perf/moe-partial-bf16`'s `0079` patch (test only).
4. `packFn` vs the reference `mhc_det.pack_fn` on real weights:
   - load `hc_attn[0]` and `hc_ffn[0]` `fn_w` `[24, 20480]` f32 from the model;
   - pack with `mhc_prefill.packFn`;
   - pack with the reference `mhc_det.pack_fn`;
   - compare byte-for-byte (same length; first differing offset if any).
   Any difference = stop; do not integrate.
5. Load the cubin with `mhc_prefill.Kernels.load`; resolve all four kernels;
   report success/failure.
6. Kernel self-check vs the reference `mhc_det` math on synthetic inputs:
   run `mhc_prefill_mega`/`li_mega` on the same tensors as the reference
   (`mhc_det.py`/`mhc_det.cu` in the vLLM kit) and compare every output bit.
   Any differing bit = reject; never accept a tolerance.
7. **Do not run a prefill A/B on this branch.** The fused path is not wired
   into `hcPrePf`; a serve A/B would measure the old path.

## Stage 2b integration (next branch)

1. Add `TF_DS_MHC_PREFILL_FUSED=1` (default off) and a cubin path/mount.
2. Map `ch.h`, `ch.x`, `ch.post`, `ch.comb`, `ch.pre`, `ch.pre_a`/`ch.pre_f`,
   `norm_w`, `fnp`, `hc_scale`, `hc_base` to the kernel arguments; pack `fnp`
   once per layer at load.
3. Run the current `hcPrePf` and the fused path on the same inputs; compare
   every output bit at T = 25, 32, 64, 128, 512, 1024, 8192. Any differing
   bit = disarm and keep the current path; never accept a tolerance.
4. Only after bitwise equality, A/B with the switch ON vs OFF on the same
   image:
   - prefill 8K/32K/64K/128K, 3 reps, salt `perf-1202`;
   - decode/multi 1/2/4 streams, 5 reps;
   - short TTFT 64/100/128, 10 reps;
   - `exact` 44/44, `validate`, `toolcheck`, `needle`;
   - both ranks: memguard/stall/pair-broken/OOM/swap.

## Gates

- `packFn` byte-for-byte vs the reference on a real `fn_w`.
- All four kernels load and resolve.
- Fused outputs bitwise equal to the reference on the synthetic check.
- Stage 2b: fused outputs bitwise equal to `hcPrePf`/`_hc_finish` at T=25…8192.
- Stage 2b A/B: prefill gain > boot noise; decode/TTFT not regressed; no
  memguard/stall/pair-broken/OOM/swap.

## Rollback

The branch has no serving effect; `git switch develop` restores the served
tree. The cubin and `runs/perf/mhc-prefill-fusion-stage2b/` are evidence; do
not delete them.

## Expected

The vLLM perf5 bundle (BF16 MoE out + fused mHC + short-prompt graph) measured
+4.9/+6.2/+8.4 % at 4K/16K/64K; the mHC part alone is unmeasured. Treat any
prefill number from this branch as **not measured** until stage 2b's bitwise
gate passes.
