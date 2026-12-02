# perf/prefill-pass-8192-v2 — 8,192-row prompt passes, AIO ring fixed

Branch: `perf/prefill-pass-8192-v2`  
Base: `develop` @ `1ed4604`  
Type: **engine patches** (`0075-pass-rows-8192.patch`, `0076-pass-rows-aio-slots.patch`), image rebuild required  
Expected: 5–15% cold prefill at 16K+; 4K roughly unchanged; memory risk is the main concern.

> v1 result (2026-12-02): the feature did not run. Every pass over 4,096 rows failed with `TooManyRows` (rank 1 `{"follow_refused":"TooManyRows"}`) because the two prompt Engram AIO rings were left at 4,096 slots; 8,192 rows need 16,384 reads. v2 sizes both rings for `2 * pass_rows_max`. The v1 memory cost was already visible: arena 3053→5486 MiB, scratch 1913→3826 MiB, MemAvailable after load 8.4/9.9→6.3/7.5 GiB.

> **Round 2 result (2026-12-02): REJECT as a default.** `0076` fixes `TooManyRows`; 8,192-row passes run. Warm runs: 2203/2429/2463/2389 and 2203/2407/2443/2358 tok/s → 8K −0.2%, 32K +0.4…+1.3%, 64K +0.9…+1.8%, 128K +0.8…+2.2% (~+1% average, not 5–15%). The 4,096 control on the same build matches develop (2196/2390/2414/2305), so the build is sound. Cost: arena 3,053→5,486 MiB, scratch 1,913→3,826 MiB, ~2.2 GiB less headroom. The first boot after the rebuild ran 64K −24% and 128K −13% (cold Engram cache; needle 107.7 s vs 81.9 s warm). Decode/TTFT/needle warm neutral; `exact.py` 44/44. Rejected as a default; keep the branch as evidence.

## Hypothesis

The reference recipe runs prefill with `MAX_NUM_BATCHED_TOKENS=8192` and its prefill scales from 2.4k tok/s at 4K to 3.3k at 16K to 3.57k at 64K. Our `0073` build runs 4,096-row passes, and our prefill is roughly flat at 2.1–2.4k. A 8,192-row pass should amortize weight reads, kernel launches and MoE tile decode over twice the rows.

This branch raises the served prompt pass ceiling to 8,192 rows. The **default is 8,192** above `TF_DS_PASS_FROM`; `TF_DS_PASS_ROWS` may be set lower (2,048..8,192) for a memory-limited run. The **resume grid stays 2,048** (`resume_rows`), and the 4,096-row `chunk_rows` stays the alignment and cache grid, so prompt-cache points, spill blocks and growth slack do not move. Only the prompt pass's row ceiling and the buffers that hold a pass grow.

## What changed

- `0075-pass-rows-8192.patch`:
  - adds `model.pass_rows_max = 8192`;
  - makes `pass_rows` default to 8,192 and lets `TF_DS_PASS_ROWS=8192` through (`passRows` checks `pass_rows_max`, not `chunk_rows`);
  - sizes the prompt chunk, `prompt2d.Two`, `EngramHost`, host position tables and Engram read-ahead for 8,192 rows;
  - keeps `chunk_rows = 4096` and `resume_rows = 2048`.
- `0076-pass-rows-aio-slots.patch`:
  - sizes both prompt Engram AIO rings (`m.paio`, `m.paio2`) for `2 * pass_rows_max` = 16,384 slots (128 MiB each);
  - fixes the v1 `TooManyRows` on every pass over 4,096 rows; the decode-round ring is unchanged.
- `docs/configuration.md` updated: `TF_DS_PASS_ROWS` range is 2,048..8,192; default 8,192; `PROMPT_ALIAS=1` scratch is roughly 3.8 GiB at 8,192 rows.
- `zig/patches/README.md` has the 0075 and 0076 rows.

The pass still runs 2,048 rows below `TF_DS_PASS_FROM=8192`; a 4K prompt is unchanged. A 16K prompt runs 2,048-row passes to 8,192, then 8,192-row passes. `POOL` must be a multiple of 8,192; `2236416` is.

## Host checks on the Pi

```sh
cd /home/pi/tmp/opencode/worktrees/engine-perf-v2   # patched engine with 0075 + 0076
zig build test
zig/tests/server/zig_test.sh   # if the host suite is available
```

Also:

```sh
bash -n start.sh
python3 scripts/test_scripts.py
```

No GPU or Spark command is run on the Pi.

## Spark test protocol (checking agent only)

1. Build the branch image on the head. Keep the checkpoint, kit, `.env`, GPU clocks, `CONTEXT`, `POOL`, `PARALLEL`, `MAX_TOKENS` and `SPILL_GIB` identical to the `develop` baseline.
2. Boot the baseline image and record cold prefill 8K/32K/64K/128K, 3 reps, fixed salt. Also record decode C1/C4 and short TTFT to check for regressions.
3. Boot the branch image with `TF_DS_PASS_ROWS=8192` (or unset, which now defaults to 8,192), `TF_DS_PASS_FROM=8192`, `PROMPT_ALIAS=1`, and repeat the same cells on a fresh server. v2 should no longer return `TooManyRows`; if it does, capture rank 1's `follow_refused` line and stop.
4. Watch memory closely:
   - `MemAvailable` on both nodes before, during and after the long prompts;
   - arena size and the “prompt pass's scratch” log line;
   - memguard log, swap-out, OOM, stall or pair-broken events.
5. If 8,192 rows do not fit, try `TF_DS_PASS_ROWS=6144` (a multiple of 2,048) before rejecting the branch. Record the exact value used.
6. A/B/A where possible: baseline, branch, baseline again. Do not compare against another day's baseline.

## Gates

- `tools/exact.py` 44/44 identical (36 prompt cases + 8 concurrent/solo cases on this kit).
- `tools/validate.py`, `tools/toolcheck.py`, `tools/needle.py` pass.
- Prefill gain must exceed the run-to-run noise, and every branch run must beat the baseline median. The expected gain is on 16K+; 4K should be neutral.
- Decode and short TTFT must not regress beyond the same noise.
- No memguard kill, OOM, swap-out spike, stall or pair-broken event. If the head's `MemAvailable` approaches the existing floor, the branch is rejected even if prefill is faster.
- `POOL` must remain 8,192-aligned; if the branch changes the required pool alignment, report it.

## Evidence to attach

- Baseline and branch JSONs under `runs/perf/prefill-pass-8192/`.
- The exact `TF_DS_PASS_ROWS` / `TF_DS_PASS_FROM` / `PROMPT_ALIAS` values used.
- Arena and scratch log lines; `MemAvailable` minima on both nodes.
- `exact.py`, `validate.py`, `toolcheck.py`, `needle.py` outputs.
- A short verdict: keep 8,192 / keep 6,144 / reject for memory / reject for no gain.

## Rollback

Remove the `0075` patch from the image and rebuild; or set `TF_DS_PASS_ROWS=4096` if the branch build still accepts the smaller value. The resume grid and spill store are unchanged, so no cache migration is needed.
