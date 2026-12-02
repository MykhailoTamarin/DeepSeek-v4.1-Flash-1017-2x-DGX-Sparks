# perf/decode-kit-32rows — native 17..32-row kit for ROUND_ROWS=32

Branch: `perf/decode-kit-32rows`  
Base: `perf/decode-k5-32rows` (which is based on `develop` @ `1ed4604`)  
Type: **recipe config + kit build tooling**, no engine source change  
Goal: test whether a native 24/32-row kit recovers the decode acceptance that collapsed on the split path.

## Why this branch exists

The v1 test (`perf/decode-k5-32rows`, 2026-12-02) was rejected:

- `ROUND_ROWS=32` with the published kit (16-row variants only) produced one 24-row round as a 16+8 split.
- Rank 1 logged `_rowmm_parts … no variant for a 24-row gate`.
- Acceptance collapsed from `0.99 / 3.71` to `0.33 / 1.01`; C4 structured fell 323.1 → 146.4 tok/s (−54.9%).
- The adaptive depth rule then stopped drafting (509 rounds, 6 drafted). Replies stayed byte-identical and `exact.py` 44/44, so it was a pure throughput loss.

The published kit has Triton variants only through 16 rows. This branch adds a host-side builder for the 17..32-row variants and keeps the `ROUND_ROWS=16..32` config from the v1 branch.

> **Round 2 result (2026-12-02): BLOCKED, not measured.** `scripts/build-kit-32rows.sh` reached `build_kit.sh` step 6, then `aot_extra.py` failed at its first import: `ModuleNotFoundError: No module named 'tensorfold'`. The `TF_REF` checkout (`deepseek-v41-zig`, `fbbc971`) has **0 Python files**; the served image has no `tensorfold` either; the kit repo has no Python tree. The tree exists only on the `deepseek-v41-tp2` branch, which does not contain `fbbc971`. The build died before touching the served kit.
>
> A read-only audit with the engine's `kit_variants.py` found 53 distinct row-dependent launches for rounds 1..32 and **18 missing**; the 24/32-row gates would still take the 16+8 split that produced the −55% result in round 1.
>
> Unblock by pointing step 6 at a `deepseek-v41-tp2` checkout at a commit matching `KIT_REF abe07c7` (or baking that Python tree into the build image), then rerun the native-kit test. Until then, this is **BLOCKED**, not a performance reject.

## What changed

- `scripts/build-kit-32rows.sh`: clones the engine at `TF_REF`, applies this recipe's `zig/patches/*.patch`, and runs the engine's `tools/dsv41-zig/build_kit.sh` with `BASE_KIT` + `EXTRA_ROWS=32`. It produces a new kit folder with an updated `MANIFEST`.
- The `ROUND_ROWS=16..32` changes from `perf/decode-k5-32rows` (`scripts/config.sh`, `start.sh`, `scripts/test_round_rows.py`).
- No engine source patch: the engine already accepts `TF_DS_ROUND_ROWS`; `0017` handles the split path when the kit lacks wider variants.

The build must run on the Spark head, not on the Raspberry Pi. The image does not contain `build_kit.sh`; the script clones the engine and applies the patches itself.

## Build the native kit

```sh
IMAGE=<engine image> \
BASE_KIT=<published kit folder> \
OUT=<new kit folder> \
scripts/build-kit-32rows.sh
```

Optional: `MANIFEST=<published kit MANIFEST>`, `TF_REPO`, `TF_REF`.

Then either:

- replace the cached kit's `kit/` with `$OUT/kit` (keep the new `MANIFEST`), or
- point `TF_DS_KIT` at `$OUT/kit` on both ranks.

Keep a copy of the published kit before replacing it.

## Host checks on the Pi

```sh
bash -n scripts/build-kit-32rows.sh
python3 scripts/test_round_rows.py
bash -n start.sh
```

No GPU or Spark command is run on the Pi.

## Spark test protocol (checking agent only)

1. Baseline: `develop` with `ROUND_ROWS` unset/16 and the published kit; record C1/C4 prose and structured, acceptance, ms/step, ITL, short TTFT, `exact.py` 44/44, `validate.py`, `toolcheck.py`, `MemAvailable`.
2. Build the native kit with the script above. Record the new kit identity (`MANIFEST` sha256, `KIT_REF`/`TF_REF`, whether the 17..32-row variants are present).
3. Boot the branch with `ROUND_ROWS=32` and the native kit. Repeat the same cells.
4. Record per-run:
   - depth/acceptance chosen by the adaptive rule;
   - C4 structured tok/s, C1/C4 prose, ms/step, ITL p50/p90/p99;
   - `exact.py` 44/44, `validate.py`, `toolcheck.py`;
   - `MemAvailable` and any memguard/stall/pair-broken event.
5. A/B/A where possible: baseline, native kit, baseline again. Do not compare against another day's baseline.

## Gates

- `exact.py` 44/44 identical, or report every divergence with top-2 margins.
- `validate.py` and `toolcheck.py` pass.
- C4 structured must recover above the baseline median; if it stays at the v1 collapse, reject the native kit.
- C4 prose and C1 must not regress beyond run-to-run noise.
- No memguard kill, OOM, swap-out spike, stall or pair-broken event.
- If the native kit does not recover acceptance, report whether the 24-row kernel is actually present in the built kit and what the rank 1 log says.

## Evidence

- Baseline and native-kit JSONs under `runs/perf/decode-kit-32rows/`.
- Kit build log and the new kit `MANIFEST`/identity.
- Per-run depth/acceptance and ms/step.
- `exact.py`, `validate.py`, `toolcheck.py` outputs.
- Verdict: keep native kit / reject / needs a fixed-depth follow-up.

## Rollback

Restore the published kit, set `ROUND_ROWS` back to empty or 16, and reboot. No engine rollback is needed.
