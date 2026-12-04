# perf/moe-partial-bf16 — test instructions (DGX Spark)

Branch: `perf/moe-partial-bf16` (base `develop`). Engine patch `0079-moe-partial-bf16.patch`.
Status: **runnable serve A/B**. Switch `TF_DS_MOE_PARTIAL_BF16=1` (default off; both ranks).
Image rebuild required (the patch changes the engine; the image hash changes).

## What it does

The MoE partial `ch.pm` is fp32 `[cap, D]`; the two ranks all-gather it as fp32
`[world, n, D]`. The patch casts `pm` to bf16 (`ops.toBf16`), all-gathers it as
`ncclBfloat16` into `gm_b`, then widens `gm_b` to the fp32 `gm` the post reads
(`ops.toF32`, exact). The exchange halves: ~84 MB → ~42 MB per layer per 8K
chunk sent per rank. The `hcPost` path is unchanged.

**Not bit-exact.** The partials round to bf16 before the cross-rank sum. The
gate is quality + non-inferiority, not `exact` identity. The 2D four-quarter
split keeps the fp32 path; the bf16 buffers add ~126 MB to the arena (the
`PROMPT_ALIAS` regions stay 1800 MiB).

The patch also fixes the `decodeLaunches` test calls for the `places` argument
the 0073/0075 series added (test only; the baseline `zig build test` otherwise
fails to compile).

## Build and boot

On the head (`administrator@192.168.88.56`), repo
`/home/administrator/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks`:

```sh
git fetch origin perf/moe-partial-bf16
git switch perf/moe-partial-bf16
git rev-parse HEAD
sha256sum .env scripts/local.sh
```

Build once (the patch changes `zig/`):

```sh
setsid nohup env PREPARE=1 ./start.sh restart > /tmp/opencode/moe-partial-bf16-build.log 2>&1 < /dev/null &
```

Wait for the image build and boot. The image hash changes; record it. If the
build's `zig build test` runs, the two spill tests may fail on the Pi/Spark
filesystem (pre-existing environment failures); the compile must pass.

## A/B protocol

Same image, same salt, same clocks, spill 64, NCCL bundle from `scripts/local.sh`.
Boot OFF (switch unset), measure; boot ON (`TF_DS_MOE_PARTIAL_BF16=1`), measure;
repeat OFF once more (A/B/A) if time allows.

```sh
# OFF
./start.sh restart

# ON — both ranks get every exported TF_DS_* through start.sh
TF_DS_MOE_PARTIAL_BF16=1 ./start.sh restart
```

Record for each boot: `git rev-parse HEAD`, image tag, GPU clocks, `CONTEXT`,
`POOL`, `PARALLEL`, `MAX_TOKENS`, `SPILL_GIB`, salt, `.env`/`local.sh` sha256.
Check `/health`, both containers, both ranks' logs for `memguard`, `stall`,
`pair-broken`, `DISABLED`, NCCL timeout, OOM/swap.

### Measurements

```sh
mkdir -p runs/perf/moe-partial-bf16
SALT=moe-bf16-$(date +%s)

# cold prefill (unique salt per boot; cached must be 0)
python3 -I tools/bench.py --model deepseek-v4.1-flash --suite prefill \
  --prefill-sizes 8192,32768,65536,131072 --reps 3 --salt "$SALT" \
  --health --metrics --out runs/perf/moe-partial-bf16/prefill-<off|on>.json

# decode / multi
python3 -I tools/bench.py --model deepseek-v4.1-flash --suite decode,multi \
  --streams 1,2,4 --reps 5 --salt "$SALT" \
  --out runs/perf/moe-partial-bf16/decode-<off|on>.json

# short TTFT (max_tokens=1 path)
python3 -I tools/bench.py --model deepseek-v4.1-flash --suite prefill \
  --prefill-sizes 64,100,128 --reps 10 --salt "$SALT" \
  --out runs/perf/moe-partial-bf16/ttft-<off|on>.json

# exact: record OFF, then ON with --like OFF (same salt/shapes); compare and report differences
PORT=8888 MODEL=deepseek-v4.1-flash python3 -I tools/exact.py record \
  --out runs/perf/moe-partial-bf16/exact-off.json --label off
PORT=8888 MODEL=deepseek-v4.1-flash python3 -I tools/exact.py record \
  --out runs/perf/moe-partial-bf16/exact-on.json --label on \
  --like runs/perf/moe-partial-bf16/exact-off.json
python3 -I tools/exact.py compare runs/perf/moe-partial-bf16/exact-off.json \
  runs/perf/moe-partial-bf16/exact-on.json | tee runs/perf/moe-partial-bf16/exact-compare.txt

# quality gates (API_KEY=0, no proxy needed)
python3 tools/validate.py http://127.0.0.1:8888 --model deepseek-v4.1-flash
PORT=8888 MODEL=deepseek-v4.1-flash python3 tools/toolcheck.py
PORT=8888 MODEL=deepseek-v4.1-flash python3 tools/needle.py
```

Also record `free -h` on both ranks after each boot, the boot log's
`KV caches`, pool, arena and `the prompt pass's scratch` lines, and the
`/metrics` cache counters.

## Gates

- Cold prefill gain at 8K/32K/64K/128K must exceed the pair's boot-to-boot
  noise; every ON boot must beat the OFF median for a keep.
- Decode/multi and short TTFT not worse than OFF by more than their spread.
- `validate` 8/8, `toolcheck` OK, `needle` CORRECT.
- `exact` differences recorded; a difference is acceptable only if the
  quality gates and a manual spot check pass. Any tool-call or needle failure
  rejects the branch.
- No memguard kill, OOM, swap-out spike, stall, pair-broken, or NCCL timeout.
- Boot arena ~3066 MiB (from 2940), `PROMPT_ALIAS` regions 1800 MiB, display
  KV 1901/0, pool 2236416.

Expected: +2–5 % prefill if the gather is a material share; decode/TTFT flat.
If the gain is within noise, reject; the branch stays as a record.

## Rollback

Unset `TF_DS_MOE_PARTIAL_BF16` and `./start.sh restart`; the image still has
the patch, but the switch is off. To return to the served tree:
`git switch develop` (the live image is `5f093eacf193`).

## Evidence

`runs/perf/moe-partial-bf16/` (JSON, logs, summary). Never delete `runs/perf/`.
Report per AGENTS §5: image/kit/env, per-size tables, verdict, rollback.
