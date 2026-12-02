# Spark agent prompt — validate performance branches

Use this prompt on the DGX Spark head. Do not run it from the Raspberry Pi.

---

You are validating performance branches for the DeepSeek-V4.1-Flash 2× DGX Spark recipe. Run on the Spark head, test one branch at a time, and return evidence. Do not modify or commit code. Do not delete checkpoints, caches, images, or worktrees. Do not change the user's `.env` permanently: export variables for a boot and restore the file afterwards.

## Safety and environment

- One branch per boot sequence. Do not stack two branches.
- Use the existing `./stop.sh` / `./start.sh` on the Sparks. Never run them from the Pi.
- Keep the same checkpoint, kit, image base, GPU clocks, `CONTEXT`, `POOL`, `PARALLEL`, `MAX_TOKENS` and `SPILL_GIB` across baseline and branch unless the branch MD says otherwise.
- Use `free -h` / `MemAvailable`, not `nvidia-smi`, for unified memory.
- Save every command line and every env value used.
- Stop the serve and confirm no GPU containers remain between branches.
- Do not run full E2E/quality suites unless the branch MD asks for them. These branches are performance A/Bs; `exact.py` + `validate.py` + `toolcheck.py` are the correctness gates.

## Baseline first

Check out `develop` at `1ed4604` (or the current baseline commit named in the branch MD) and record:

- cold prefill 8K / 32K / 64K / 128K, 3 reps, fixed salt;
- C1 prose and C1 structured/code, C4 prose and C4 structured, 5 reps;
- short TTFT 27/47/77/117 tokens, 5 reps;
- acceptance length / accepted-over-drafted, ms/step, ITL p50/p90/p99;
- `MemAvailable` minimum on both nodes;
- `exact.py`, `validate.py`, `toolcheck.py`, `needle.py`;
- startup time and any memguard/stall/pair-broken event.

Store baseline evidence under `runs/perf/baseline/`. Use the same fixed salt for baseline and branch.

## Branches to test, in this order

### 1. `perf/nccl-env` — env-only

Read `docs/perf/nccl-env.md` on the branch.

- No image rebuild.
- Boot baseline, then the same image with the NCCL bundle exported.
- Test the bundle as a whole first; if it gains, bisect `NCCL_CROSS_NIC`, `NCCL_PROTO`, `NCCL_MAX_NCHANNELS` and the buffer sizes one at a time.
- Decode should not change (our decode uses the RDMA ring). Prefill is the target.
- If a variable hangs or regresses, drop it and report which one.

### 2. `perf/decode-k5-32rows` — 32-row rounds

Read `docs/perf/decode-k5-32rows.md` on the branch.

- The branch allows `ROUND_ROWS=16..32`.
- Test `ROUND_ROWS=32` with the published kit first (the engine splits 24-row rounds into 16+8 pieces).
- If possible, build the 17..32-row kit variants with the engine's `tools/dsv41-zig/build_kit.sh` (`BASE_KIT`, `EXTRA_ROWS=32`, `MANIFEST`, `IMAGE`) and repeat with the native kit.
- The served depth rule is adaptive; record the depth/acceptance it chooses. Do not force k=5.
- Target cell: C4 structured (“Count from 1 to 200. Output only the numbers, separated by commas.”). Also check C4 prose and C1 for regressions.
- If the adaptive rule stays at depth 3 at 4 streams even with 32-row rounds, report that; it is a follow-up branch trigger.

### 3. `perf/prefill-pass-8192` — 8,192-row passes

Read `docs/perf/prefill-pass-8192.md` on the branch.

- Image rebuild required (`0075-pass-rows-8192.patch`).
- Baseline: `develop` default 4,096-row passes.
- Branch: default 8,192 rows (`TF_DS_PASS_ROWS` unset or 8,192), `TF_DS_PASS_FROM=8192`, `PROMPT_ALIAS=1`.
- Watch memory before performance: arena, “prompt pass's scratch”, `MemAvailable`, memguard.
- If 8,192 rows do not fit, try `TF_DS_PASS_ROWS=6144` and record it.
- Target: 16K/32K/64K/128K cold prefill; 4K should be neutral. Check decode/TTFT regressions.

## Commands

Use the recipe's own tools and fixed salts. Example shapes:

```sh
python3 -I tools/bench.py --suite prefill --prefill-sizes 8192,32768,65536,131072 \
  --reps 3 --salt <fixed> --out runs/perf/<branch>/prefill.json

python3 -I tools/bench.py --suite decode,multi --streams 1,2,4 \
  --reps 5 --salt <fixed> --out runs/perf/<branch>/decode.json
```

For the structured C4 cell, use the same “Count from 1 to 200…” prompt for baseline and branch; save the raw replies and acceptance counters.

Correctness and memory:

```sh
python3 -I tools/exact.py <the branch MD's invocation>
python3 -I tools/validate.py <url> --model DeepSeek-V4.1-Flash-1017
API_URL=<url> python3 -I tools/toolcheck.py
python3 -I tools/needle.py <the branch MD's invocation>
```

Check both ranks' logs for `memguard`, `stall`, `pair-broken`, `DISABLED`, NCCL timeout, OOM or swap-out.

## Gates

- `exact.py` 44/44 identical (36 prompt cases + 8 concurrent/solo cases on this kit), or report every divergence with the top-2 margins. Deeper decode depth can change near-ties; do not silently accept it.
- `validate.py` and `toolcheck.py` pass.
- No memguard kill, OOM, swap-out spike, stall or pair-broken event.
- Prefill gain must exceed run-to-run noise and every branch run must beat the baseline median.
- Decode and short TTFT must not regress beyond the same noise.
- If a branch is memory-limited, report the exact value that fit and the minimum `MemAvailable`.
- If a branch is neutral or worse, say so plainly; a rejected branch is a valid result.

## Evidence to return

- Baseline vs branch table: prefill 8K/32K/64K/128K; C1/C4 prose/structured; TTFT; acceptance; ms/step; ITL; memory minima.
- The exact env values and image/kit IDs.
- `exact.py`, `validate.py`, `toolcheck.py`, `needle.py` outputs.
- Paths to all JSON/log files under `runs/perf/<branch>/`.
- Per-branch verdict: keep / reject / needs follow-up, with one paragraph of reasoning.
- Any blocker or anomaly (NCCL hang, kit build failure, memguard trip, pair-broken).

Do not test branches that are not listed. Do not merge anything. Return the evidence to the recipe owner.
