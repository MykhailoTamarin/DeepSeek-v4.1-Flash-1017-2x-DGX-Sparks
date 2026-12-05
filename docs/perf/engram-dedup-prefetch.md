# perf/engram-dedup-prefetch — Engram dedup + prefetch

Branch: `perf/engram-dedup-prefetch` (forked from `perf/prefill-profile` @ `8313327`; `develop` untouched).
Status: **scaffold — implementation + A/B by the Spark agent; all results stay on this branch.** Read first:
- `docs/perf/prefill-profile-next-plan.md` (the ranking and the next-lever plan)
- `runs/perf/prefill-profile-2026-12-05/REPORT.md` + `SUMMARY.md` (the phase profile)

## Why this branch

The `RANK1_PROFILE=2` profile (image `35c3eeadf58b`, FP8 MoE on) shows `engram` at
**21.1 / 22.6 / 23.2 / 21.5 %** of prefill at 8K/32K/64K/128K — a flat, per-chunk cost, second only to
attention at 128K. The engine already has O_DIRECT/AIO. The vLLM perf3 reference adds **in-block dedup
+ next-block prefetch**; that is the remaining piece. A 20–30 % Engram reduction is **+4.5–6.9 %**
overall prefill (see the plan doc for the arithmetic).

Do **not** conflate this with the rejected `engram-512b` / `ENGRAM_LEAD` experiments; those changed the
block size/lead, not the read dedup/prefetch.

## What to implement

One switch is enough for the A/B: `TF_DS_ENGRAM_FAST=1` (default off; unset = current path). If dedup
and prefetch can be separated cleanly, use `TF_DS_ENGRAM_DEDUP` and `TF_DS_ENGRAM_PREFETCH` for
attribution; the A/B then runs each vs both. Per-boot env only; both ranks must agree; do not edit
`.env` or `scripts/local.sh`.

- **Dedup:** within a prompt block, hash/sort the Engram row indices; read each unique row once and
  broadcast it to the members. Keep the on-disk format unchanged; the output must be bit-exact.
- **Prefetch:** issue the next block's Engram reads before the current block's compute, keeping the
  existing AIO ring and O_DIRECT path. Do not change the block boundaries or the spill/cache format.
- **Self-check / fallback:** on the first calls, compare the Engram rows/output against the current
  path; any mismatch, error or timeout disarms to the current path for the rest of the process. Log
  the self-check line (rows, bytes, cos/max_rel or a bit-exact flag) and the disarm reason.
- **Files:** find the engine's Engram read path in the TensorFold source (`zig/src/families/dsv41/`
  — the exact file names are in the engine tree; inspect before editing) and the vLLM kit's perf3
  reference in its `docker/patch/`. Add the switch to the engine env plumbing and to the patch series
  if this branch ships a patch (`zig/patches/README.md`).
- **Checks:** `zig build test` (expect the same environment failures as the current tree); `bash -n
  start.sh scripts/*.sh`; host compile if a CUDA file is touched. Do not merge to `develop`.

## Test plan (Spark agent)

1. **Preflight (read-only).** Record HEAD, `.env` and `scripts/local.sh` sha256, live image, clocks,
   `CONTEXT=1048576`, `POOL=2236416`, `PARALLEL=4`, `MAX_TOKENS=65536`, `SPILL_GIB=64`; `free -h` and
   `df -h ~` on both Sparks; spill namespaces. The live serve is `35c3eeadf58b`; do not change it until
   the build step.
2. **Implement on this branch**, commit and push to `origin/perf/engram-dedup-prefetch` (same branch; do not create another branch). Build the image on the head:
   `PREPARE=1 ./start.sh restart` detached; boot with the switch **off** first, then **on**.
3. **Boot checks (each boot):** `/health` ok, `warming:false`; both containers Up; both ranks' logs
   show KV `1901 MiB` display / `0` host, pool `2236416`, arena `3053`, `the ranks agreed`, FP8
   self-check ok; no `memguard`, `stall`, `pair-broken`, `DISABLED`, NCCL timeout, OOM or swap.
4. **A/B on one image**, same salt per boot, spill 64, NCCL bundle, 2,190/2,184 MHz:
   - cold prefill 8K/32K/64K/128K, 3 reps, `cached=0`:
     ```sh
     PORT=8888 MODEL=deepseek-v4.1-flash python3 -I tools/bench.py --suite prefill \
       --prefill-sizes 8192,32768,65536,131072 --reps 3 --salt "$SALT" --health --metrics \
       --out runs/perf/engram-dedup-prefetch/prefill-<off|on>.json
     ```
   - decode/multi 1/2/4, 5 reps; short TTFT 64/100/128, 10 reps;
   - `validate` 8/8, `toolcheck` OK, `needle` CORRECT; `exact` differences recorded (FP8 is not
     bit-exact; do not use identity as the gate);
   - both ranks: KV/pool/arena, MemAvailable minima, memguard/stall/pair-broken/OOM/swap.
5. **Optional attribution:** one `RANK1_PROFILE=2` boot per arm at 128K to confirm the `engram` phase
   drops. `--profile 2` syncs every chunk: use it only for the phase share, not for the A/B tok/s.
6. **Gates:** the `engram` phase drops; the overall prefill gain is above boot noise; decode/TTFT
   non-inferior; `validate`/`toolcheck`/`needle` pass; KV/pool/arena unchanged; no errors. If any gate
   fails, disarm the switch and reject.
7. **Adopt on this branch only** (no `develop` merge). Commit and push the result to `perf/engram-dedup-prefetch` (same branch). Restore the live serve to `35c3eeadf58b`:
   `env -u TF_DS_ENGRAM_FAST PREPARE=0 ./start.sh restart`; verify image, `/health`, KV 1901/0, pool
   2236416, arena 3053, `the ranks agreed`, FP8 self-check, `toolcheck`, temp-0 smoke `DEPLOYMENT OK`;
   `.env`/`local.sh` unchanged; no test switch in either container.
8. **Report:** write `runs/perf/engram-dedup-prefetch/REPORT.md` and `SUMMARY.md` with branch/SHA,
   image, config, A/B table, optional `engram` phase, quality/memory, verdict (adopt/reject/blocked),
   evidence paths, exact commands, deviations. Keep the raw JSON/logs. Commit and push the report to
   `perf/engram-dedup-prefetch` (same branch).

## Result delivery (must)

- Stay on `perf/engram-dedup-prefetch` for the whole task; do not create another branch for the test.
- Commit the implementation/patch, the evidence (`runs/perf/engram-dedup-prefetch/`), and
  `REPORT.md`/`SUMMARY.md` to this branch.
- Push to `origin/perf/engram-dedup-prefetch` (the same branch) at the end. Do not push to `develop`
  or any other branch.
- If the test is rejected or blocked, still commit and push the evidence and report to this branch;
  do not discard it.
- Report the final branch SHA and the evidence paths.

## Expected

+4–7 % prefill if dedup/prefetch removes 20–30 % of the Engram phase; medium effort. If the gain is
within the pair's boot noise, reject. The `engram` phase is flat across sizes, so the gain should be
visible at every size; a 128K-only gain is suspicious.

## Safety

- One branch per boot sequence; no stacking; no `develop` merge/push. All results go to
  `perf/engram-dedup-prefetch`; do not create or push another branch.
- Per-boot env only; do not edit `.env` or `scripts/local.sh`; restore them byte-identical.
- Detached restarts; wait for `/health`; never leave the serve half-started.
- Use `free -h` / `MemAvailable`, not `nvidia-smi` for memory.
- Never delete `runs/perf/`, checkpoints, images or worktrees.
- The live serve is shared; restore it after the tests.

## Handoff prompt (for the Spark agent)

```text
You are the DGX Spark integration/test agent for the TensorFold DeepSeek-V4.1-Flash-1017 kit.
Branch: perf/engram-dedup-prefetch
File: docs/perf/engram-dedup-prefetch.md
Read that file first and follow it exactly. Use the spark-testing skill.
Commit and push all results to perf/engram-dedup-prefetch (same branch).
Do not push to develop or any other branch. Restore the live serve at the end.
Report the A/B, the gates, the evidence paths, and the final branch SHA.
```
