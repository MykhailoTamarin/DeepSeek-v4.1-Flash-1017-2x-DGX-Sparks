# perf/moe-fp8-tuning — FP8 MoE shared-expert / K=2/2 tuning

Branch: `perf/moe-fp8-tuning` (forked from `perf/engram-dedup-prefetch` @ `219fead`; `develop` untouched).
Status: **scaffold — implementation + A/B by the Spark agent.** Read first:
- `LOCAL.md` §1–§4; **do not redo §3.28** (Engram dedup/prefetch is dead).
- `docs/perf/prefill-profile-next-plan.md` (the ranking and the next-lever plan).
- `runs/perf/moe-prefill-fp8-mul1/REPORT.md` + `profile-ac71470c9512.log` (the FP8 MoE record).

## Why this branch

The 12-05 phase profile puts `moe` at **32.6 / 28.8 / 27.3 / 26.0 %** of prefill at 8K/32K/64K/128K —
the largest phase at 8K/32K and still second at 128K. FP8 already made it ~2× faster than bf16, but the
per-call ratios are uneven:

| call | K | ratio (bf16 / fp8) |
|---|---|---|
| routed, K=3/3 | 3/3 | 1.9–2.6× |
| routed, K=2/2 | 2/2 | 1.3–1.6× |
| shared expert | 4/4, 4/5, 5/5 | 1.2–1.3× |

The shared expert and K=2/2 calls are the low-ratio ones. A 10–20 % MoE improvement is **+2.7–5.5 %**
overall prefill at 128K (and +3.4–6.9 % at 8K). This branch tunes the work-list/tile for those cases,
not the FP8 algorithm.

## What to implement

- Inspect `zig/patches/0075-moe-prefill-fp8.patch`, `zig/kernels/cuda/moe_prefill_fp8.cu`,
  `moe_prefill_fp8.zig`, and the reference `zig/reference/moe_prefill/moe_prefill_tc.cuh`. Find the
  work-list grouping: the shared expert is launched as its own group (K 4/5 vs the routed 2/3), and the
  K=2/2 layers use the same tile as K=3/3.
- Try a **shared-expert-specific tile/rows/blocks** (more parallelism for the single-expert group) and a
  **K=2/2-specific tile** (the kernel may be under-occupied at K=2). Keep the same FP8 decode/scales and
  the same self-check; the output must stay inside the FP8 band (`cos >= 0.996`, `rms <= 0.08`).
- Add a switch `TF_DS_MOE_FP8_TUNE=1` (default off; unset = the current `0075` path) or a parameter
  chosen at boot. Per-boot env only; both ranks; do not edit `.env` or `scripts/local.sh`.
- Keep the first-call self-check and the disarm-to-bf16 fallback; log the per-call ratio and any disarm.
- Add a patch `0077-moe-fp8-tuning.patch` if the branch ships a patch; update `zig/patches/README.md`.
- `zig build test` (expect the same environment failures as the tree); `bash -n start.sh scripts/*.sh`;
  host compile if a CUDA file is touched. Do not merge to `develop`.

## Test plan (Spark agent)

1. **Preflight (read-only).** Record HEAD, `.env` and `scripts/local.sh` sha256, live image, clocks,
   `CONTEXT=1048576`, `POOL=2236416`, `PARALLEL=4`, `MAX_TOKENS=65536`, `SPILL_GIB=64`; `free -h` and
   `df -h ~` on both Sparks; spill namespaces. The live serve is `35c3eeadf58b`; do not change it until
   the build step.
2. **Implement on this branch**, commit and push to `origin/perf/moe-fp8-tuning` (same branch; do not
   create another branch). Build the image on the head: `PREPARE=1 ./start.sh restart` detached; boot
   with the switch **off** first, then **on**.
3. **Boot checks (each boot):** `/health` ok, `warming:false`; both containers Up; both ranks' logs show
   KV `1901 MiB` display / `0` host, pool `2236416`, arena `3053`, `the ranks agreed`, FP8 self-check
   ok; no `memguard`, `stall`, `pair-broken`, `DISABLED`, NCCL timeout, OOM or swap.
4. **A/B on one image**, same salt per boot, spill 64, NCCL bundle, 2,190/2,184 MHz:
   - cold prefill 8K/32K/64K/128K, 3 reps, `cached=0`:
     ```sh
     PORT=8888 MODEL=deepseek-v4.1-flash python3 -I tools/bench.py --suite prefill \
       --prefill-sizes 8192,32768,65536,131072 --reps 3 --salt "$SALT" --health --metrics \
       --out runs/perf/moe-fp8-tuning/prefill-<off|on>.json
     ```
   - decode/multi 1/2/4, 5 reps; short TTFT 64/100/128, 10 reps;
   - `validate` 8/8, `toolcheck` OK, `needle` CORRECT; `exact` differences recorded (FP8 is not
     bit-exact; do not use identity as the gate);
   - both ranks: KV/pool/arena, MemAvailable minima, memguard/stall/pair-broken/OOM/swap.
5. **Optional attribution:** one `RANK1_PROFILE=2` boot per arm at 128K to confirm the `moe` phase drops.
   `--profile 2` syncs every chunk: use it only for the phase share, not for the A/B tok/s.
6. **Gates:** the `moe` phase drops; the overall prefill gain is above boot noise; decode/TTFT
   non-inferior; `validate`/`toolcheck`/`needle` pass; KV/pool/arena unchanged; no errors. If any gate
   fails, disarm the switch and reject.
7. **Adopt on this branch only** (no `develop` merge). Commit and push the result to
   `perf/moe-fp8-tuning` (same branch). Restore the live serve to `35c3eeadf58b`:
   `env -u TF_DS_MOE_FP8_TUNE PREPARE=0 ./start.sh restart`; verify image, `/health`, KV 1901/0, pool
   2236416, arena 3053, `the ranks agreed`, FP8 self-check, `toolcheck`, temp-0 smoke `DEPLOYMENT OK`;
   `.env`/`local.sh` unchanged; no test switch in either container.
8. **Report:** write `runs/perf/moe-fp8-tuning/REPORT.md` and `SUMMARY.md` with branch/SHA, image,
   config, A/B table, optional `moe` phase, quality/memory, verdict (adopt/reject/blocked), evidence
   paths, exact commands, deviations. Keep the raw JSON/logs. Commit and push the report to
   `perf/moe-fp8-tuning` (same branch).

## Result delivery (must)

- Stay on `perf/moe-fp8-tuning` for the whole task; do not create another branch for the test.
- Commit the implementation/patch, the evidence (`runs/perf/moe-fp8-tuning/`), and `REPORT.md`/`SUMMARY.md`
  to this branch.
- Push to `origin/perf/moe-fp8-tuning` (the same branch) at the end. Do not push to `develop` or any
  other branch.
- If the test is rejected or blocked, still commit and push the evidence and report to this branch;
  do not discard it.
- Report the final branch SHA and the evidence paths.

## Expected

+2–5 % prefill if the shared-expert/K=2/2 tiles improve; medium effort. If the gain is within the pair's
boot noise, reject. The `moe` phase is largest at 8K/32K, so the gain should show there first; a
128K-only gain is suspicious.

## Safety

- One branch per boot sequence; no stacking; no `develop` merge/push. All results go to
  `perf/moe-fp8-tuning`; do not create or push another branch.
- Per-boot env only; do not edit `.env` or `scripts/local.sh`; restore them byte-identical.
- Detached restarts; wait for `/health`; never leave the serve half-started.
- Use `free -h` / `MemAvailable`, not `nvidia-smi` for memory.
- Never delete `runs/perf/`, checkpoints, images or worktrees.
- The live serve is shared; restore it after the tests.

## Handoff prompt (for the Spark agent)

```text
You are the DGX Spark integration/test agent for the TensorFold DeepSeek-V4.1-Flash-1017 kit.
Branch: perf/moe-fp8-tuning
File: docs/perf/moe-fp8-tuning.md
Read that file first and follow it exactly. Use the spark-testing skill.
Start from LOCAL.md §1–§4; do not redo anything in §3 (engram dedup/prefetch is dead — §3.28).
Live serve is 35c3eeadf58b; .env and scripts/local.sh must stay byte-identical.
Per-boot env only, detached restarts, boot checks per LOCAL.md §4, restore the live serve at the end.
Commit and push all results to perf/moe-fp8-tuning (same branch); never push develop or another branch.
Report the A/B, the gates, the evidence paths, and the final branch SHA.
```
