# perf/nccl-env-adopt — adopt the measured prefill NCCL bundle

Branch: `perf/nccl-env-adopt`  
Base: `perf/nccl-env` (which is based on `develop` @ `1ed4604`)  
Type: **config + docs**, no image rebuild  
Measured gain: **+1.5–1.7% cold prefill; decode unchanged**. Confirmed in round 2 and live on the pair.

## Measured result (2026-12-02, Spark pair)

Baseline `develop` / `1ed4604`, image `tensorfold-dsv41:exl3-tp2-9a3a1f100bf5`, kit `abe07c7d509a`, salt `perf-1202`, `SPILL_GIB=0`, clocks 2190/2184 MHz:

| run | 8K | 32K | 64K | 128K |
|---|---:|---:|---:|---:|
| baseline 1 | 2208 | 2398 | 2420 | 2338 |
| baseline 2 (A/B/A) | 2185 | 2391 | 2413 | 2329 |
| bundle run 1 | 2242 | 2432 | 2457 | 2372 |
| bundle run 2 | 2241 | 2428 | 2452 | 2368 |

The bundle was reproduced twice on all four sizes; both runs beat both baseline boots. `exact.py` 44/44 IDENTICAL; validate/toolcheck/needle pass; decode and TTFT flat.

Bisect:

- `CROSS_NIC` / `NCHANNELS` / buffers / `PROTO=Simple` alone: +0.1 / +0.0 / +0.6 / +0.2% (≤64K).
- `NCHANNELS+buffers`: +1.5 / +1.7 / +1.6 / +0.1%.
- No single variable reproduces the full gain; it is superadditive. `CROSS_NIC` adds only the 128K part.

Blocker: `NCCL_PROTO='^LL128'` is refused by `scripts/nodes.sh` (allowlist rejects `^`; `./start.sh` dies "nothing started"). The measured bundle therefore used `NCCL_PROTO=Simple`, which was neutral. Nothing is lost by leaving `NCCL_PROTO` unset.

## Round 2 confirmation (2026-12-02, 5-rep A/B)

Same setup; baseline A2 and bundle B2, 5 reps:

| run | 8K | 32K | 64K | 128K |
|---|---:|---:|---:|---:|
| baseline A2 | 2207 | 2398 | 2415 | 2333 |
| bundle B2 | 2240 | 2436 | 2454 | 2373 |
| delta | +1.5% | +1.6% | +1.6% | +1.7% |

Decode/TTFT flat: C1 61.5 / 128.1 / 90.8, C4 structured 321.7, TTFT 121/151/200/253 ms. `exact.py` 44/44 IDENTICAL, validate passed, toolcheck OK, needle 82.3 s CORRECT. The four `NCCL_*` values were confirmed on both ranks; no NCCL/memguard/stall/pair-broken event.

**Verdict: KEEP (confirmed).** This is what the pair is running now.

## What changed

- `scripts/local.sh.example`: adds the measured bundle as an exported block:

```sh
export NCCL_CROSS_NIC=0
export NCCL_MAX_NCHANNELS=8
export NCCL_BUFFSIZE=1048576
export NCCL_LL128_BUFFSIZE=262144
```

- `docs/configuration.md`: documents the bundle, the measured gain, and why `NCCL_PROTO` is left unset.

No `NCCL_PROTO` is adopted. `^LL128` was not testable; `Simple` was neutral.

## How to adopt

Copy the block into the head's `scripts/local.sh` (not `.env`; it is sourced before `start.sh`), or export the same variables in the environment used to launch `./start.sh`. `scripts/nodes.sh` forwards every exported `NCCL_*` to both ranks.

Do not add `NCCL_PROTO='^LL128'` until `scripts/nodes.sh` accepts `^`; do not add `NCCL_PROTO=Simple` for performance, because it measured neutral.

## Confirmation test (checking agent)

1. Boot baseline `develop` with the existing `scripts/local.sh` and record cold prefill 8K/32K/64K/128K, 3 reps, fixed salt.
2. Add the four exports to `scripts/local.sh` and boot the same image. Record the same cells.
3. Confirm:
   - prefill gain is in the +1.3–1.5% range and every run beats the baseline median;
   - decode C1/C4 and short TTFT are unchanged within noise;
   - `exact.py` 44/44, `validate.py`, `toolcheck.py`, `needle.py` pass;
   - no NCCL timeout, hang, memguard kill, OOM, stall or pair-broken event.
4. If a variable causes a hang, remove it and record which one. `CROSS_NIC` is the only one with a 128K-specific effect; `NCHANNELS+buffers` carry the main gain.

## Evidence

The measured evidence is in `runs/perf/` from the `perf/nccl-env` run (`RESULTS.md`, `SESSION.md`, JSONs). This branch is the adoption candidate; the agent should add a short confirmation run under `runs/perf/nccl-env-adopt/`.

## Rollback

Remove the four exports from `scripts/local.sh` and reboot. No image rollback is needed.
