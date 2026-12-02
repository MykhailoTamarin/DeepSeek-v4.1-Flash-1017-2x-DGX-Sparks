# perf/engram-512b — 512-byte O_DIRECT alignment for Engram tables

Branch: `perf/engram-512b`  
Base: `develop` @ `c3af0ab`  
Type: **engine patch** (`0077-engram-direct-512.patch`), image rebuild required  
Switch: `TF_DS_ENGRAM_DIRECT_512=1` on both ranks; default off (4 KiB path).

## Hypothesis

Engram rows are FP8 rows far smaller than a 4 KiB block. Our default O_DIRECT path widens every row read to a 4 KiB span; the reference recipe uses 512-byte O_DIRECT spans and measured a large Engram read-time reduction. A 512-byte span should cut read amplification and cold-prefill Engram time, especially at 64K/128K.

Expected: 3–8% cold prefill, more at 64K/128K; decode may improve slightly. This is not a decode-first branch.

## What changed

`0077-engram-direct-512.patch`:

- `core/direct_io`: adds a per-file `direct_align` (default 4 KiB) and `File.openAligned`; the buffer stays 4096-aligned, which also satisfies 512.
- `engram_io`: when `TF_DS_ENGRAM_DIRECT_512=1`, opens Engram shards with 512-byte O_DIRECT alignment and stores the table's alignment; the direct gather uses it. If 512-byte O_DIRECT is refused, it logs a warning and reads buffered.
- `engram_aio`: the prompt AIO ring keeps its 4096-aligned 8 KiB slots, but its read offsets/lengths use the table's alignment.
- Default behavior is unchanged: unset means the 4 KiB path.

The patch applies after `0074`; it is based on `develop` `c3af0ab` (which includes the NCCL adoption).

## Host checks on the Pi

```sh
cd /home/pi/tmp/opencode/worktrees/engine-engram512
zig build test
```

Current result: 438/441 tests pass. The 3 failures are pre-existing spill/RDMA tests caused by this Pi’s environment (the same failures on the baseline), not the patch. `0077` applies cleanly after `0074`.

No GPU or Spark command is run on the Pi.

## Spark test protocol (checking agent only)

1. Baseline: `develop` image, `TF_DS_ENGRAM_DIRECT_512` unset, local Engram tables on both ranks, `SPILL_GIB=0`, fixed salt. Record cold prefill 8K/32K/64K/128K, 3 reps; decode C1/C4; short TTFT; `MemAvailable`.
2. Build the branch image with `0077`.
3. Boot with `TF_DS_ENGRAM_DIRECT_512=1` on both ranks (export it in `scripts/local.sh`; `start.sh` forwards `TF_DS_*` to both). Confirm the log line `engram: direct reads ask for 512-byte alignment`; if a shard refuses 512-byte O_DIRECT, capture the warning.
4. Repeat the same cells on a fresh server.
5. Check both ranks' logs for `engram:` warnings, read failures, memguard, stall, pair-broken, OOM or swap-out.
6. A/B/A where possible: baseline, 512, baseline again. Do not compare against another day's baseline.

## Gates

- `exact.py` 44/44 identical.
- `validate.py`, `toolcheck.py`, `needle.py` pass.
- Cold prefill gain must exceed run-to-run noise and every 512 run must beat the baseline median. The expected gain is at 32K+; 8K may be neutral.
- Decode and short TTFT must not regress beyond noise.
- No memguard kill, OOM, swap-out spike, stall or pair-broken event.
- If 512-byte O_DIRECT is refused and the branch reads buffered, report it as inconclusive/reject; do not claim a direct-read gain.
- If a read fails, report the exact shard and log line; reject the branch.

## Evidence to attach

- Baseline and branch JSONs under `runs/perf/engram-512b/`.
- The exact `TF_DS_ENGRAM_DIRECT_512` value and both ranks' `engram:` log lines.
- `exact.py`, `validate.py`, `toolcheck.py`, `needle.py` outputs.
- `MemAvailable` minima and any memguard/stall/pair-broken event.
- Verdict: keep 512 / reject for no gain / reject for fallback/read failure.

## Rollback

Unset `TF_DS_ENGRAM_DIRECT_512` and reboot; the 4 KiB path is the default. Removing `0077` from the image restores the old behavior.
