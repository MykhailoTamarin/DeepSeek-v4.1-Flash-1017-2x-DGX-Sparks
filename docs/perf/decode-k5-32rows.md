# perf/decode-k5-32rows — 32-row decode rounds for deeper speculation

Branch: `perf/decode-k5-32rows`  
Base: `develop` @ `1ed4604`  
Type: **recipe config + kit build** (no engine source change in this branch)  
Expected: C4 structured decode up to +20–30%; C4 prose roughly flat; C1 roughly flat. Higher ITL is possible.

## Hypothesis

The served engine does **not** use the recording tool's hardcoded `draft.depth` table (`5,5,3,3`). It uses the adaptive depth rule in `zig/src/core/lanes/depth.zig`, which chooses a depth from measured acceptance and round cost. At `PARALLEL=4` and the current `ROUND_ROWS=16`, the per-stream draft room is about `16 / 4 - 1 = 3`, so the rule cannot verify more than 3 drafts even when acceptance is high.

The reference recipe's perf5 A/B shows what deeper verification buys on highly draftable output:

| Their C4 distinct | Tiered (`1-2:5,3-4:3`) | Uniform k=5 |
|---|---:|---:|
| Structured | 211.4 tok/s, acceptance 3.99 | **276.2 tok/s, acceptance 5.94** |
| Prose | 105.1 tok/s | 107.1 tok/s |

This branch raises the round-row ceiling to 32 so the adaptive rule has room to choose deeper. It does **not** force uniform k=5; that is deliberate, because forcing k=5 can hurt prose and ITL. The agent should record the depth and acceptance the engine actually chooses.

## What changed

- `scripts/config.sh`: `ROUND_ROWS` may be empty or **16..32**.
- `start.sh`: accepts `ROUND_ROWS` 16..32 and passes it to both ranks.
- `scripts/test_round_rows.py`: covers 16, 17, 31, 32 and rejects 15, 33, 48, 0, garbage.
- No engine source patch: the engine already accepts `TF_DS_ROUND_ROWS`; `0017` already splits rounds above 16 into 16-row MoE pieces when the kit lacks wider variants.

## Important kit dependency

`ROUND_ROWS=32` alone is **not** enough for the full gain. The pinned kit `abe07c7` has Triton variants only through 16 rows. With it, a 24-row round is split into 16+8-row MoE pieces by `0017`; the branch still tests whether deeper verification pays, but it measures the split path, not a native 24/32-row kernel.

For the native path, build the 17..32-row kit variants on the head with the engine's `tools/dsv41-zig/build_kit.sh` from `0017`:

```sh
# On the head, in an engine checkout with the recipe patches applied:
tools/dsv41-zig/build_kit.sh --dry-run
BASE_KIT=<published kit folder> \
EXTRA_ROWS=32 \
MANIFEST=<published kit MANIFEST> \
IMAGE=<engine image> \
tools/dsv41-zig/build_kit.sh <new kit folder>
```

Then point `TF_DS_KIT` at the new kit (or replace the cached kit folder) for both ranks. See `zig/patches/README.md` (0017) and `docs/PORT-RECIPE.md` for the kit workflow. This build is a Spark-side step; do not run it from the Raspberry Pi.

If the kit build is not available, run the branch with the split path and report that caveat explicitly. Do not claim a native 32-row result.

## Host checks on the Pi

```sh
python3 scripts/test_round_rows.py
bash -n start.sh
python3 scripts/test_scripts.py
```

No GPU or Spark command is run on the Pi.

## Spark test protocol (checking agent only)

1. Fresh restart of the baseline (`ROUND_ROWS` unset/16), same image and `.env` as `develop`.
2. Record C1/C4 prose and structured decode, 5 reps, plus short TTFT 27/47/77/117 tokens.
   - Use a structured prompt equivalent to the reference's "Count from 1 to 200. Output only the numbers, separated by commas." This is the cell where deeper verification shows up.
3. Restart with `ROUND_ROWS=32` and the same kit (split path), then repeat.
4. If the kit build is available, restart with the 17..32-row kit and `ROUND_ROWS=32`, then repeat.
5. Record per-run:
   - decode tok/s per stream and aggregate;
   - acceptance length / accepted-over-drafted;
   - ms/step and inter-token latency p50/p90/p99;
   - `exact.py` 36/36;
   - `validate.py`, `toolcheck.py`;
   - `MemAvailable` minimum and any memguard/stall/pair-broken event.
6. A/B/A where possible: baseline, 32-row split, 32-row native, baseline again. Do not compare against a baseline from another day.

## Gates

- `tools/exact.py` 44/44 identical (36 prompt cases + 8 concurrent/solo cases on this kit) to the baseline for the same prompts. If the deeper depth changes greedy bits on a near-tie, record it and compare top-2 margins; do not silently accept a divergence.
- `validate.py` and `toolcheck.py` pass.
- C4 structured gain must exceed the run-to-run noise and every 32-row run must beat the baseline median.
- C4 prose and C1 must not regress beyond the same noise. If prose regresses, report the tradeoff; do not promote a structured-only win as a universal default.
- No memguard kill, OOM, swap-out spike, stall, or pair-broken event.
- If the adaptive rule stays at depth 3 at 4 streams even with `ROUND_ROWS=32`, report it. That is the trigger for a follow-up branch with a fixed-depth knob; do not add that knob speculatively here.

## Evidence to attach

- Baseline and branch JSONs under `runs/perf/decode-k5-32rows/`.
- Per-run depth/acceptance and ms/step.
- The exact structured prompt text used.
- `exact.py`, `validate.py`, `toolcheck.py` outputs.
- Kit identity: `KIT_REF`, whether 17..32-row variants were present, and the split/native path.
- A short verdict: keep split path / keep native path / reject / needs fixed-depth follow-up.

## Rollback

Set `ROUND_ROWS` back to empty or 16 and use the published kit. The config change is inert at 16; no engine rollback is needed.
