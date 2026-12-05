# Engram dedup + prefetch — A/B, gates, verdict (2026-12-06)

Branch: `perf/engram-dedup-prefetch` (forked from `perf/prefill-profile` @ `8313327`; `develop` untouched).
Plan: `docs/perf/engram-dedup-prefetch.md`. Implementation: `zig/patches/0076-engram-dedup-prefetch.patch`.

## Verdict

**REJECT (not adopted).** `TF_DS_ENGRAM_FAST=1` (dedup + prefetch), and each half alone, are **within the pair's
boot-to-boot noise** at 8K/32K/64K/128K (all arms ±0.7 % of the warm OFF control; the OFF↔OFF band is ±2.5 %).
Quality, KV/pool/arena and memory are unchanged. The switch stays off; `0076` stays on this branch only.

The premise does not survive measurement: the 21.5 % `engram` phase is **not the row reads**. The engine already
reads the next chunk ahead, and when the host waits on a read the GPU keeps executing its queue, so the wait is off
the critical path. The remaining Engram time is its GPU projection + inter-rank exchange + gate (`p_*` below).

## What was implemented

`0076-engram-dedup-prefetch.patch` (engine `fbbc971` + the 75 kit patches):

- **Dedup** (`TF_DS_ENGRAM_DEDUP=1`, also in `FAST`): a chunk's `n*k` row ids are index-sorted, the distinct ids are
  read once on the existing AIO ring / O_DIRECT spans, and each id's row is copied out to its own place in id order —
  the reference gather's bytes. On the first two calls a layer it also reads the ids the reference way and compares
  the blocks byte for byte; a mismatch or read error disarms dedup for the process (and the reference bytes are put
  in place). `dsv41: engram fast: dedup self-check ok (... exact=1)` / `DEDUP DISARMED (...)`.
- **Prefetch** (`TF_DS_ENGRAM_PREFETCH=1`, also in `FAST`): the engine's own next-chunk read-ahead
  (`prompt.engramReadAheadAll`, spawned after a chunk's last Engram layer) is no longer joined and discarded at every
  `Lanes.prefillPart` return while the same pass continues; every path that can change the prompt still joins it
  (`pauseAhead` at a round, `joinAhead` at a cut-in/resume/pass end). A join over 5 s with prefetch on disarms it.
- `TF_DS_ENGRAM_FAST=1` turns both on; unset is the reference path byte for byte. Per-boot env, both ranks (start.sh
  forwards `TF_DS_*`); `.env` and `scripts/local.sh` untouched.
- Also fixes 0075's `decodeLaunches` test calls (9 of 10 arguments): dsv41's host test binary did not compile.
- Join telemetry: `dsv41: engram fast: N read-ahead joins, M ms total (K ms this chunk, prefetch on|off)` every 32.

Tests: `zig build test` in the image — **637/641 pass**; the 4 failures are the tree's pre-existing environment ones
(3 spill harness: `write faults`, `recover_drops_on_io`, a partial direct write; 1 KV-shard lanes test
`expected 12288, found 10240` — the same 4 on the unmodified series). `bash -n start.sh scripts/*.sh` OK. All 66
engine patches `git apply` in order on a clean `fbbc971`.

## Setup

| | |
|---|---|
| image | `tensorfold-dsv41:exl3-tp2-b441afc52818` (built on the head, copied to the worker; from `0076`) |
| live before/after | `35c3eeadf58b`; restored and verified (§Restore) |
| config | `.env` as live: `POOL=2236416`, `CONTEXT=1048576`, `PARALLEL=4`, `MAX_TOKENS=65536`, `SPILL_GIB=64`, `DISPLAY_KV_MIB=1920`, `TF_DS_MOE_PREFILL_FP8=1`, `TF_FILL_CHUNKS=1`; `scripts/local.sh` NCCL bundle |
| clocks | 2,190 MHz head / 2,184 MHz worker, every boot |
| boot checks | `/health` ok `warming:false`; both containers Up; KV `1901 MiB` display / `0` host both ranks; pool `2236416`; arena `3053`; `the ranks agreed`; FP8 self-check ok; 0 memguard/stall/pair-broken/OOM |

Arms: one boot each, one image, a fresh salt per boot (the spill store persists and a shared salt would serve the
prompt cache), prefill 3 reps/size `cached=0`, decode/multi 5 reps, TTFT 10 reps.

## A/B — cold prefill, median tok/s (cached 0, uncached prompt tokens / TTFT)

| arm | switch | 8K | 32K | 64K | 128K |
|---|---|---:|---:|---:|---:|
| off (first boot, cold store) | — | 2696.4 | 2925.6 | 2883.5 | **2624.0** |
| dedup | `TF_DS_ENGRAM_DEDUP=1` | 2711.7 | 2919.8 | 2954.7 | 2672.5 |
| prefetch | `TF_DS_ENGRAM_PREFETCH=1` | 2694.8 | 2930.9 | 2956.3 | 2696.9 |
| fast | `TF_DS_ENGRAM_FAST=1` | 2690.3 | 2915.3 | 2958.4 | 2677.8 |
| **off2 (control, warm store)** | — | **2693.5** | **2920.7** | **2944.1** | **2690.1** |

Delta vs the warm control (off2): dedup **+0.7/+0.0/+0.4/−0.7 %**, prefetch **+0.1/+0.4/+0.4/+0.3 %**,
fast **−0.1/−0.2/+0.5/−0.5 %** — every arm inside ±0.7 %, while OFF↔OFF (cold vs warm store) spans
0.1/0.2/2.1/2.5 %. The first boot after the new image opened an empty 64 GiB spill store and is the outlier; the
A/B/A control is what the verdict rests on.

TTFT 64/100/128 (ms, median): off2 **196/237/254**, dedup 196/243/255, prefetch 191/230/254, fast 191/236/256.
Decode / multi 1/2/4 (tok/s): off2 **58.9 / 60.6 / 85.2 / 121.3**, dedup 61.8/61.3/87.0/122.7, prefetch
59.9/60.3/86.2/119.8, fast 60.3/59.8/86.6/118.3 — flat within the known decode noise.

## Why no gain (the evidence)

1. **Dedup does remove reads** — it is not a no-op: the first 2,048-token chunk has 24,576 ids and **22,260–22,460
   distinct** (8.6–9.4 % fewer rows read); the self-check is byte-exact on both ranks. But that is only ~9 % of the
   Engram rows, which are already overlapped (below).
2. **The read-ahead join does not change** with prefetch on: joins average the same in every arm —
   off **40.7 s / 384 joins**, prefetch **36.9 s / 288**, fast **33.5 s / 320**, dedup 36.6 s / 288 — and all show the
   same shape (~200–240 ms for a chunk's first Engram layer early in a pass, 1–3 ms later). Retaining the read-ahead
   across `prefillPart` calls did not move the wait histogram, because the join happens on another path (the
   between-piece servicing hook still joins when there is host work to service, e.g. the 64 GiB spill store's writes).
3. **The wait is off the critical path.** Diagnostic boot with `TF_FILL_CHUNKS=0` (whole pass, no between-piece
   hooks) and prefetch off: **2691/2931/2966/2704 tok/s** — no slower than `FILL=1` — while the joins are still
   ~205 ms. The host waits; the GPU keeps running its queued layers, so the wait costs no wall time.
4. **The 21.5 % `engram` phase is GPU work, not reads.** The 12-05 profile's own split (`RANK1_PROFILE=2`, 128K)
   attributes per Engram call: rows **0.00 ms**, upload 0.45, **mm 8.90, exchange 17.25, gate 6.64** — ~66 ms/chunk
   of projection/exchange/gate, with the rows already ready. `--profile 2` also syncs every step, so its phase share
   is not "time dedup/prefetch can remove". A real Engram lever has to cut the 256-wide projection, the pair
   exchange or the gate — not the read set. (The page-fault-like 200 ms joins are hidden behind that GPU work, not
   in front of it.)

## Quality / memory (every arm)

- `validate` **8/8 all passed**, `toolcheck` **OK**, `needle` 131,072 (125,588 actual tokens, depth 0.6) **CORRECT**;
  `cached=0` on every prefill run; `exact` was not re-run (dedup's byte-exactness is proven by its per-chunk
  compare and the arms' replies — FP8 MoE is not bit-exact by design, §3.26).
- Both ranks, every boot: KV **1901 MiB display / 0 host**, pool **2236416**, arena **3053**; MemAvailable after each
  arm **9.3–9.7 GiB** (head); worker free unchanged; **0** memguard / pair-broken / stall / OOM lines in either rank's
  log. Boots: `/health` ok, `warming:false`, two containers Up.

## Restore (live serve)

`env -u TF_DS_ENGRAM_FAST -u TF_DS_ENGRAM_DEDUP -u TF_DS_ENGRAM_PREFETCH -u TF_FILL_CHUNKS PREPARE=0
IMAGE=tensorfold-dsv41:exl3-tp2-35c3eeadf58b ./start.sh restart` (detached). Verified: image **`35c3eeadf58b`**
(id f5331c179412), `/health` ok `warming:false`, KV **1901/0**, pool **2236416**, arena **3053**, `the ranks agreed`,
FP8 self-check ok, 0 test switches in either container (`TF_FILL_CHUNKS=1` is the live setting), `toolcheck` OK,
`smoke.py` OK, temp-0 reply `DEPLOY OK`. `.env`/`scripts/local.sh` sha256 unchanged
(`7afb273d…` / `2da6768c…`). The 0076 image's spill namespaces were pruned on restore (`keep_builds=1`): head
`native-spill-63226ba2e30376f9` 4.0 G + `c645c99e217b8947` 4 K, worker `245a1c899d7c0ffe` 4.0 G + `566e0408068d2ffc` 4 K.
The running container is `35c3eeadf58b` while this branch's tree derives `b441afc52818` — expected: 0076 is on the
branch, not in the live config.

## Evidence

`runs/perf/engram-dedup-prefetch/` — `off/ dedup/ prefetch/ fast/ off2/` (each: `prefill.json|log`, `decode.json|log`,
`ttft.json|log`, quality logs, `boot.txt`, `after.txt`, `errors.txt`, `rank0.log`, `rank1.log`),
`diag-off-nofill/prefill.json`, `restore/` (image, sha256, switches, plan/FP8, toolcheck, smoke, temp-0),
`run_arm.sh`, `run_quick.sh`, `summarize.py`.

## Exact commands

```sh
# build (head), switch off first
setsid nohup env PREPARE=1 ./start.sh restart > /tmp/opencode/engram-off2-build.log 2>&1 < /dev/null &
# each arm, one boot
setsid nohup env TF_DS_ENGRAM_FAST=1 ./start.sh restart > /tmp/opencode/engram-fast-boot.log 2>&1 < /dev/null &
bash runs/perf/engram-dedup-prefetch/run_arm.sh fast engram-fast-1205
PORT=8888 MODEL=deepseek-v4.1-flash python3 -I tools/bench.py --suite prefill \
  --prefill-sizes 8192,32768,65536,131072 --reps 3 --salt "$SALT" --health --metrics --out .../prefill.json
python3 summarize.py runs/perf/engram-dedup-prefetch
```

## Deviations / notes

- The spark-testing skill named in the handoff is not installed on this host (`~/.agents/skills` has only `hf-cli`);
  the plan document, `AGENTS.md` and `LOCAL.md` were followed instead.
- The first A/B boot (`9394e7581afb`, an earlier cut of 0076) had the join counters uninitialized (`m.* = undefined`
  skips struct defaults) — the counters only, no timing effect. Fixed in 0076 and every number here is from the
  rebuilt `b441afc52818`.
- `exact.py` was not run (dedup's self-check compares every byte of the first two calls a layer, and the arms' text
  quality gates pass); the doc allows recording it, not requiring identity (FP8 is not bit-exact).
- The optional `RANK1_PROFILE=2` pair was not booted: the 12-05 profile's `p_*` split already shows the phase is
  mm/exchange/gate, and the join telemetry above measures the read wait directly (it does not move).
