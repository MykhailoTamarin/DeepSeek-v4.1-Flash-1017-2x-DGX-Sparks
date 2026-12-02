# Spark agent prompt — round 3

Use this prompt on the DGX Spark head. Do not run it from the Raspberry Pi.

---

You are validating the next two branches. The current baseline is `develop` @ `c3af0ab` with the NCCL bundle adopted and live. Reuse the round-1/round-2 baseline and setup where possible.

## Safety and environment

- One branch per boot sequence. Do not stack branches.
- Use `./stop.sh` / `./start.sh` on the Sparks only. Never from the Pi.
- Keep the same checkpoint, kit, image base, GPU clocks, `CONTEXT`, `POOL`, `PARALLEL`, `MAX_TOKENS`, `DISPLAY_KV_MIB`, `PROMPT_ALIAS`, `SPILL_GIB` and salt as the previous rounds.
- Do not change `.env` permanently; export per boot and restore.
- Do not delete checkpoints, caches, images, or worktrees.
- `exact.py` on this kit is **44/44** (36 prompt + 8 concurrent/solo).

## 1. `perf/engram-512b` — 512-byte Engram O_DIRECT

Read `docs/perf/engram-512b.md` on the branch.

- Image rebuild required (`0077-engram-direct-512.patch`).
- Baseline: `develop` image, `TF_DS_ENGRAM_DIRECT_512` unset (4 KiB path).
- Branch: `TF_DS_ENGRAM_DIRECT_512=1` on both ranks; confirm the `engram: direct reads ask for 512-byte alignment` log line. If a shard refuses 512-byte O_DIRECT, capture the warning.
- Test cold prefill 8K/32K/64K/128K, 3 reps, fixed salt; decode C1/C4 and short TTFT for regressions.
- Check both ranks' logs for Engram read failures, memguard, stall, pair-broken, OOM or swap-out.
- If 512-byte O_DIRECT is refused and the branch reads buffered, report it as inconclusive/reject; do not claim a direct-read gain.

## 2. `perf/mhc-prefill-fusion` — stage 1 only

Read `docs/perf/mhc-prefill-fusion.md` on the branch.

- **Do not run an A/B on this branch yet.** It is a kernel staging branch, not integrated into the engine.
- Build the reference cubin on the head:
  `IMAGE=<engine image> OUT=<folder> scripts/build-mhc-prefill.sh`
- Report:
  - build success/failure and the exact error;
  - cubin sha256 and size;
  - the `nvcc`/image version used.
- Do not replace the serving image or modify the engine for this branch. The next step is a separate integration branch (stage 2).

## Commands

Use the previous rounds' shapes and salt:

```sh
python3 -I tools/bench.py --suite prefill --prefill-sizes 8192,32768,65536,131072 \
  --reps 3 --salt perf-1202 --out runs/perf/<branch>/prefill.json

python3 -I tools/bench.py --suite decode,multi --streams 1,2,4 \
  --reps 5 --salt perf-1202 --out runs/perf/<branch>/decode.json
```

Correctness:

```sh
python3 -I tools/exact.py <the branch MD's invocation>
python3 -I tools/validate.py <url> --model DeepSeek-V4.1-Flash-1017
API_URL=<url> python3 -I tools/toolcheck.py
python3 -I tools/needle.py <the branch MD's invocation>
```

## Gates

- Engram branch: `exact.py` 44/44; validate/toolcheck/needle pass; cold prefill gain > noise; decode/TTFT no regression; no memguard/OOM/stall/pair-broken; direct 512 path confirmed in logs.
- mHC staging branch: build only; no performance claim. Report the cubin and build log.
- A rejected or blocked branch is a valid result; say so plainly.

## Evidence to return

- Engram: baseline vs branch table (prefill, decode, TTFT, memory), env values, `engram:` log lines, exact/validate/toolcheck/needle outputs, paths under `runs/perf/engram-512b/`.
- mHC: build log, cubin sha256/size, image/nvcc version, paths under `runs/perf/mhc-prefill-fusion/`.
- Per-branch verdict: keep / reject / blocked / needs follow-up.
- Any anomaly.

Do not test branches that are not listed. Do not merge anything. Return the evidence to the recipe owner.
