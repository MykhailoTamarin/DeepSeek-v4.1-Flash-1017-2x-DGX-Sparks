# perf/mhc-prefill-fusion-stage2 — stage 2a scaffolding

Branch: `perf/mhc-prefill-fusion-stage2`  
Base: `develop` @ `12341e0`  
Type: **engine patch** (`0078-mhc-prefill-stage2.patch`), image rebuild required  
Status: **STAGE 2A ONLY** — loader/launcher + host `fnp` packer; not integrated into `hcPrePf`; do not run a performance A/B yet.

## What this branch adds

- `mhc_prefill.zig`:
  - loads the reference cubin and resolves `mhc_prefill_mega`, `mhc_prefill_li_mega`, `mhc_prefill_post_li`, `mhc_prefill_coef`;
  - launches `mega`/`liMega` with the reference argument order;
  - `packFn`: host-side port of `mhc_det.pack_fn` for `fn_w` [24, K] f32 → stage-major RNE-TF32 `fnp` bytes.
- `dsv41.zig`: imports the module and compiles its tests.
- `0078-mhc-prefill-stage2.patch`: applies after `0074`.

No serving behavior changes. `hcPrePf` remains the only path; no switch, no buffers, no self-check yet.

## Host checks on the Pi

```sh
cd /home/pi/tmp/opencode/worktrees/engine-mhc-stage2
zig build test
```

Current result: 431/434 tests pass. The 3 failures are the same pre-existing spill/RDMA environment failures on this Pi. The `packFn` tests (zero input, one-value RNE high half) pass.

`0078` applies cleanly after `0074`. No GPU or Spark command is run on the Pi.

## Spark checks for stage 2a (checking agent only)

1. Build the stage-1 cubin if it is not already present:
   `IMAGE=<engine image> OUT=<folder> scripts/build-mhc-prefill.sh` (from `perf/mhc-prefill-fusion`).
2. Build the stage-2a image with `0078`; confirm the module compiles in the image.
3. Compare `packFn` against the reference `mhc_det.pack_fn` on at least one real `hc_attn[0]` and `hc_ffn[0]`
   (`fn_w` [24, 20480] f32):
   - same byte length;
   - byte-for-byte equality;
   - report the first differing offset if any.
   This is a host/GPU-side packing check; no serving change.
4. Load the cubin with `mhc_prefill.Kernels.load` and resolve all four kernels; report success/failure.
5. Do **not** run a prefill A/B on this branch. The fused path is not wired in yet.

## Stage 2b (next branch, not this one)

1. Add `TF_DS_MHC_PREFILL_FUSED=1` (default off) and a cubin path/mount.
2. Map `ch.h`, `ch.x`, `ch.post`, `ch.comb`, `ch.pre`, `ch.pre_a`/`ch.pre_f`, `norm_w`, `fnp`, `hc_scale`,
   `hc_base` to the kernel arguments; pack `fnp` once per layer at load.
3. Run the current `hcPrePf` and the fused path on the same inputs; compare every output bit. Any differing bit =
   disarm and keep the current path; never accept a tolerance.
4. Only after bitwise equality, A/B with the switch ON vs OFF on the same image:
   - prefill 8K/32K/64K/128K, 3 reps, salt `perf-1202`;
   - decode/multi 1/2/4 streams, 5 reps;
   - short TTFT 64/100/128, 10 reps;
   - `exact.py` 44/44, `validate.py`, `toolcheck.py`, `needle.py`;
   - both ranks: memguard/stall/pair-broken/OOM/swap.
5. Report per AGENTS §5; update LOCAL.md per AGENTS §8.

## Gates for stage 2b

- Bitwise equality against `hcPrePf`/`_hc_finish` on real weights at T = 25, 32, 64, 128, 512, 1024, 8192.
- `exact.py` 44/44 identical.
- `validate.py`, `toolcheck.py`, `needle.py` pass.
- Prefill gain > run-to-run noise; decode/TTFT not regressed.
- No memguard kill, OOM, swap-out spike, stall or pair-broken.
- If any bit differs, reject the fused path; do not promote a tolerance-based change.

## Rollback

Stage 2a has no serving effect. Stage 2b must keep the current path as the default and the switch off; removing the
patch restores it.
