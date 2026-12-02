# Spark agent prompt — follow-up round

Use this prompt on the DGX Spark head after the first round (2026-12-02). Do not run it from the Raspberry Pi.

---

You are validating the follow-up performance branches. The first round is complete:

- `perf/nccl-env`: KEEP candidate, +1.3–1.5% prefill, decode unchanged.
- `perf/decode-k5-32rows`: REJECT, C4 structured −54.9%; 24-row split had no native variant and acceptance collapsed.
- `perf/prefill-pass-8192`: REJECT as tested, `TooManyRows` on every pass >4,096 rows.

The first-round evidence is in `runs/perf/` (`RESULTS.md`, `SESSION.md`, JSONs). Reuse the baseline and setup from that round where possible; if the baseline is not preserved, rerun it with the same salt and settings.

## Safety and environment

- One branch per boot sequence. Do not stack branches.
- Use `./stop.sh` / `./start.sh` on the Sparks only. Never from the Pi.
- Keep the same checkpoint, kit, image base, GPU clocks, `CONTEXT`, `POOL`, `PARALLEL`, `MAX_TOKENS`, `DISPLAY_KV_MIB`, `PROMPT_ALIAS` and `SPILL_GIB` as the first round unless the branch MD says otherwise.
- Do not change `.env` permanently; export per boot and restore.
- Do not delete checkpoints, caches, images, or worktrees.
- `exact.py` on this kit is **44/44** (36 prompt + 8 concurrent/solo), not 36.

## Branches to test

### 1. `perf/nccl-env-adopt` — confirm the adopted NCCL bundle

Read `docs/perf/nccl-env-adopt.md`.

- No image rebuild.
- The branch adds the measured bundle to `scripts/local.sh.example` and docs:
  `NCCL_CROSS_NIC=0 NCCL_MAX_NCHANNELS=8 NCCL_BUFFSIZE=1048576 NCCL_LL128_BUFFSIZE=262144`.
- `NCCL_PROTO` is deliberately unset: `^LL128` is refused by `scripts/nodes.sh`; `Simple` was neutral.
- Confirm +1.3–1.5% prefill and no decode/TTFT regression. Check `exact.py` 44/44, validate/toolcheck/needle, and no NCCL hang.
- If a variable hangs, remove it and report which one.

### 2. `perf/prefill-pass-8192-v2` — 8,192-row passes with the AIO fix

Read `docs/perf/prefill-pass-8192.md`.

- Image rebuild required; the branch has `0075-pass-rows-8192.patch` + `0076-pass-rows-aio-slots.patch`.
- v1 failed with `TooManyRows` because both prompt Engram AIO rings were 4,096 slots; 8,192 rows need 16,384 reads. v2 sizes both rings for `2 * pass_rows_max`.
- Baseline: `develop` 4,096-row passes. Branch: default 8,192 (`TF_DS_PASS_ROWS` unset or 8,192), `TF_DS_PASS_FROM=8192`, `PROMPT_ALIAS=1`.
- Watch memory first: v1 already used arena 5486 MiB, scratch 3826 MiB, MemAvailable 6.3/7.5 GiB after load. v2 adds 128 MiB per prompt AIO ring.
- If 8,192 does not fit, try `TF_DS_PASS_ROWS=6144` and record it.
- Target: 16K/32K/64K/128K cold prefill; 4K neutral. Check decode/TTFT regressions.

### 3. `perf/decode-kit-32rows` — native 17..32-row kit

Read `docs/perf/decode-kit-32rows.md`.

- Build the native kit on the head with `scripts/build-kit-32rows.sh`:
  `IMAGE=<image> BASE_KIT=<published kit> OUT=<new kit> scripts/build-kit-32rows.sh`.
- The image does not contain `build_kit.sh`; the script clones the engine at `TF_REF`, applies the recipe patches, and runs `tools/dsv41-zig/build_kit.sh` with `EXTRA_ROWS=32`.
- Replace the cached kit's `kit/` with the new kit (keep the new `MANIFEST`), or point `TF_DS_KIT` at the new kit.
- Boot with `ROUND_ROWS=32` and repeat the C4 structured cell. Record the adaptive depth/acceptance.
- v1 collapsed to acceptance 0.33/1.01 and 146.4 tok/s; the native kit must recover acceptance and C4 structured above baseline. If it does not, report whether the 24-row variant is actually present.
- Check C4 prose and C1 for regressions; `exact.py` 44/44; validate/toolcheck.

## Commands

Use the first-round command shapes and fixed salt:

```sh
python3 -I tools/bench.py --suite prefill --prefill-sizes 8192,32768,65536,131072 \
  --reps 3 --salt perf-1202 --out runs/perf/<branch>/prefill.json

python3 -I tools/bench.py --suite decode,multi --streams 1,2,4 \
  --reps 5 --salt perf-1202 --out runs/perf/<branch>/decode.json
```

For C4 structured, use the same “Count from 1 to 200…” prompt as the first round; save raw replies and acceptance counters.

Correctness:

```sh
python3 -I tools/exact.py <the branch MD's invocation>
python3 -I tools/validate.py <url> --model DeepSeek-V4.1-Flash-1017
API_URL=<url> python3 -I tools/toolcheck.py
python3 -I tools/needle.py <the branch MD's invocation>
```

## Gates

- `exact.py` 44/44 identical, or report every divergence with top-2 margins.
- `validate.py` and `toolcheck.py` pass.
- No memguard kill, OOM, swap-out spike, stall, pair-broken or NCCL hang.
- Prefill gain must exceed noise; decode/TTFT must not regress beyond noise.
- For `prefill-pass-8192-v2`, if `TooManyRows` still appears, capture rank 1's `follow_refused` line and stop.
- For `decode-kit-32rows`, if acceptance stays collapsed, reject and report the kit identity.
- A rejected branch is a valid result; say so plainly.

## Evidence to return

- Baseline vs branch table for each branch: prefill, C1/C4 prose/structured, TTFT, acceptance, ms/step, ITL, memory minima.
- Exact env, image, kit identity, and whether the 17..32-row variants were present.
- `exact.py`, `validate.py`, `toolcheck.py`, `needle.py` outputs.
- Paths under `runs/perf/<branch>/`.
- Per-branch verdict: keep / reject / needs follow-up, with reasoning.
- Any blocker or anomaly.

Do not test branches that are not listed. Do not merge anything. Return the evidence to the recipe owner.
