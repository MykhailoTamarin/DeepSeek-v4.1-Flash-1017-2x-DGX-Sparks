# perf/nccl-env — prefill NCCL environment A/B

Branch: `perf/nccl-env`  
Base: `develop` @ `1ed4604`  
Type: **environment-only** (no code or image change)  
Expected: 3–6% cold prefill at 8K–64K; decode should be unchanged because our decode path uses the RDMA ring, not NCCL.

## Hypothesis

The reference recipe sets a prefill-oriented NCCL bundle:

```sh
NCCL_CROSS_NIC=0
NCCL_MAX_NCHANNELS=8
NCCL_PROTO=^LL128
NCCL_BUFFSIZE=1048576
NCCL_LL128_BUFFSIZE=262144
```

Our `scripts/nodes.sh` already finds and forwards both RoCE rails, but it does not set these values. Their perf4 receipt attributes part of its 4K/16K prefill gain to dual-rail RoCE plus these NCCL settings. Our prefill is the place to test them; our decode is not.

## What to test

Run on the Sparks only. Do not run these commands from the Raspberry Pi.

1. Boot the current `develop` image with the existing `.env` and record the baseline:
   - cold prefill 8K / 32K / 64K / 128K, 3 reps, fixed salt;
   - C1 prose + C1 structured/code, C4 prose + C4 structured, 5 reps;
   - short TTFT 27/47/77/117 tokens, 5 reps;
   - `MemAvailable` minimum on both nodes.
2. Boot the same image with the NCCL bundle exported. Keep everything else identical:
   - image, checkpoint, kit, `CONTEXT`, `POOL`, `PARALLEL`, `MAX_TOKENS`, `SPILL_GIB`, GPU clocks, `.env`.
3. Repeat the same cells on the same boot, then repeat the baseline once more (A/B/A) so the result is not a single-boot artifact.
4. If the bundle gains, bisect one variable at a time:
   - `NCCL_CROSS_NIC=0` alone;
   - `NCCL_PROTO=^LL128` alone;
   - `NCCL_MAX_NCHANNELS=8` alone;
   - the two buffer sizes alone.

## Where to put the variables

Export them in `scripts/local.sh` (the file `start.sh` sources) or in the environment used to launch `./start.sh`. `scripts/nodes.sh` forwards every `NCCL_*` variable to both ranks except the ones it owns (`NCCL_SOCKET_IFNAME`, `NCCL_IB_HCA`, `NCCL_IB_GID_INDEX`, `NCCL_RAILS`).

Suggested block:

```sh
export NCCL_CROSS_NIC=0
export NCCL_MAX_NCHANNELS=8
export NCCL_PROTO='^LL128'
export NCCL_BUFFSIZE=1048576
export NCCL_LL128_BUFFSIZE=262144
```

## Gates

- `tools/exact.py` 44/44 identical (36 prompt cases + 8 concurrent/solo cases on this kit).
- `tools/validate.py`, `tools/toolcheck.py`, `tools/needle.py` pass.
- No NCCL timeout, hang, or pair-broken event in either rank's log.
- No memguard kill; `MemAvailable` stays above the existing floor.
- Prefill median gain must exceed the run-to-run noise, and every NCCL run must beat the baseline median. A single lucky run is not enough.
- Decode must not regress beyond the same noise. If decode regresses, report it even if prefill gains; this bundle is prefill-only by design.
- If a variable causes a hang or a large regression, drop it and keep the rest; record which one.

## Evidence to attach

- Baseline and NCCL run JSONs under `runs/perf/nccl-env/`.
- Both ranks' startup lines showing the forwarded `NCCL_*` values.
- `exact.py`, `validate.py`, `toolcheck.py`, `needle.py` outputs.
- `MemAvailable` minima and any memguard/NCCL error lines.
- A short verdict: keep / reject / keep with variables X, Y.

## Rollback

Unset the variables and reboot the original `.env`. No image rollback is needed because this branch has no code change.
