# perf/moe-fp8-weight-reuse — cut MoE weight bytes

Branch: `perf/moe-fp8-weight-reuse` (forked from `perf/moe-fp8-tuning` @ `a956ad7`; `develop` untouched).
Status: **scaffold — implementation + A/B by the Spark agent.**

Read first: `LOCAL.md` §1–§4, §3.27–§3.29; `docs/perf/prefill-profile-next-plan.md`;
`runs/perf/moe-fp8-tuning/REPORT.md` + `SUMMARY.md`.

## Why this branch

The 12-05 phase profile puts `moe` at **32.6 / 28.8 / 27.3 / 26.0 %** of prefill at 8K/32K/64K/128K.
FP8 already made it ~2× faster than bf16, but the `gu` kernel is **bandwidth-bound**: its 55,312 B smem
was 1 CTA/SM on the 102,400 B/SM carveout, and fixing it to 36,880 B (2 CTAs) changed nothing
(`perf/moe-fp8-tuning` @ `a956ad7`, §3.29, flat ±0.4 %). The occupancy/pipeline tuning is dead.

The remaining lever is to **cut the MoE weight bytes**. The `gu` kernel decodes the trellis per 64-row
item; an expert with 96 rows (4,096-row pass, ~48 routed rows/expert at 2K) is split into two 64-row
items (64 + 32), so the same expert trellis is decoded twice. Reusing the decoded trellis across the
two items — or a 128-row `gu` tile — cuts the weight bytes per row. Target: **−10 % moe = +2.6–3.3 %
prefill**.

Do **not** redo Engram dedup/prefetch (§3.28, dead) or the FP8 MoE `gu` stage/occupancy tuning
(§3.29, flat).

## What to implement

Two candidate shapes; pick the one that fits the work-list/tile without changing the FP8 numerics:

- **Option A — reuse the decoded trellis across a 96-row expert.** Merge the two 64-row items of a
  96-row expert into one 96-row tile, or keep the two items but decode the trellis once and share the
  decoded fragments across both. The weight bytes are read once per expert instead of twice.
- **Option B — 128-row `gu` tile.** Decode the trellis once per 128 rows and reuse it across the tile;
  this needs a register/epilogue refactor (more accumulators, wider epilogue). Higher risk, larger
  weight-byte cut.

Implementation notes:
- Inspect `zig/patches/0075-moe-prefill-fp8.patch`, `0077-moe-fp8-tuning.patch`,
  `zig/kernels/cuda/moe_prefill_fp8.cu`, `moe_prefill_fp8.zig`, and the reference
  `zig/reference/moe_prefill/moe_prefill_tc.cuh`. Find the work-list grouping (`group_count`,
  `group_place`, `work_list`), the 64-row item boundary, and where the trellis is decoded.
- Add `TF_DS_MOE_FP8_WIDE=1` (default off; unset = the current `0075` path) or a boot parameter.
  Per-boot env only; both ranks; do not edit `.env` or `scripts/local.sh`.
- Keep the FP8 decode/scales and the first-call self-check; the output must stay inside the FP8 band
  (`cos >= 0.996`, `rms <= 0.08`). Any mismatch/error disarms to the current path.
- Add a patch `0078-moe-fp8-weight-reuse.patch`; update `zig/patches/README.md`.
- `zig build test` (expect the same environment failures as the tree); `bash -n start.sh scripts/*.sh`;
  host compile if a CUDA file is touched. Do not merge to `develop`.

## Test plan (Spark agent)

1. **Preflight (read-only).** Record HEAD, `.env` and `scripts/local.sh` sha256, live image, clocks,
   `CONTEXT=1048576`, `POOL=2236416`, `PARALLEL=4`, `MAX_TOKENS=65536`, `SPILL_GIB=64`; `free -h` and
   `df -h ~` on both Sparks; spill namespaces. The live serve is `35c3eeadf58b`; do not change it until
   the build step.
2. **Implement on this branch**, commit and push to `origin/perf/moe-fp8-weight-reuse` (same branch; do
   not create another branch). Build the image on the head: `PREPARE=1 ./start.sh restart` detached;
   boot with the switch **off** first, then **on**.
3. **Boot checks (each boot):** `/health` ok, `warming:false`; both containers Up; both ranks' logs show
   KV `1901 MiB` display / `0` host, pool `2236416`, arena `3053`, `the ranks agreed`, FP8 self-check
   armed; no `memguard`, `stall`, `pair-broken`, `DISABLED`, NCCL timeout, OOM or swap.
4. **A/B on one image**, same salt per boot, spill 64, NCCL bundle, 2,190/2,184 MHz. **Use a warm
   control:** the first post-build boot is cold (empty spill store, cold pages); do not use it as the
   control. Run A/B/A (off → on → off) or warm the first boot before measuring.
   - cold prefill 8K/32K/64K/128K, 3 reps, `cached=0`:
     ```sh
     PORT=8888 MODEL=deepseek-v4.1-flash python3 -I tools/bench.py --suite prefill \
       --prefill-sizes 8192,32768,65536,131072 --reps 3 --salt "$SALT" --health --metrics \
       --out runs/perf/moe-fp8-weight-reuse/prefill-<off|on>.json
     ```
   - decode/multi 1/2/4, 5 reps; short TTFT 64/100/128, 10 reps;
   - `validate` 8/8, `toolcheck` OK, `needle` CORRECT; `exact` differences recorded (FP8 is not
     bit-exact; do not use identity as the gate);
   - both ranks: KV/pool/arena, MemAvailable minima, memguard/stall/pair-broken/OOM/swap.
5. **Optional attribution:** one `RANK1_PROFILE=2` boot per arm at 128K to confirm the `moe` phase drops.
   `--profile 2` syncs every chunk: use it only for the phase share, not for the A/B tok/s.
6. **Gates:** the `moe` phase drops; the overall prefill gain is above boot noise; decode/TTFT
   non-inferior; `validate`/`toolcheck`/`needle` pass; self-check armed (`cos >= 0.996`, `rms <= 0.08`);
   KV 1901/0, pool 2236416; no errors. If any gate fails, disarm the switch and reject.
7. **Adopt on this branch only** (no `develop` merge). Commit and push the result to
   `perf/moe-fp8-weight-reuse` (same branch). Restore the live serve to `35c3eeadf58b`:
   `env -u TF_DS_MOE_FP8_WIDE PREPARE=0 ./start.sh restart`; verify image, `/health`, KV 1901/0, pool
   2236416, arena 3053, `the ranks agreed`, FP8 self-check, `toolcheck`, temp-0 smoke `DEPLOYMENT OK`;
   `.env`/`local.sh` unchanged; no test switch in either container.
8. **Report and LOCAL.md:** write `runs/perf/moe-fp8-weight-reuse/REPORT.md` and `SUMMARY.md` with
   branch/SHA, image, config, A/B table, optional `moe` phase, quality/memory, verdict
   (adopt/reject/blocked), evidence paths, exact commands, deviations. Update `LOCAL.md` §3 (new
   settled entry), §5 (change log), and §6.2 (rejected, if rejected); keep it compact per AGENTS §8.4.
   Commit and push the report and LOCAL.md to `perf/moe-fp8-weight-reuse` (same branch).

## Result delivery (must)

- Stay on `perf/moe-fp8-weight-reuse` for the whole task; do not create another branch for the test.
- Commit the implementation/patch, the evidence (`runs/perf/moe-fp8-weight-reuse/`), `REPORT.md`/
  `SUMMARY.md`, and the `LOCAL.md` update to this branch.
- Push to `origin/perf/moe-fp8-weight-reuse` (the same branch) at the end. Do not push to `develop` or
  any other branch.
- If the test is rejected or blocked, still commit and push the evidence and report to this branch;
  do not discard it.
- Report the final branch SHA and the evidence paths.

## Expected

−10 % moe = **+2.6–3.3 %** prefill if the trellis reuse lands; if the gain is within the pair's boot
noise, reject. The `moe` phase is largest at 8K/32K, so the gain should show there first; a 128K-only
gain is suspicious.

## Safety

- One branch per boot sequence; no stacking; no `develop` merge/push. All results go to
  `perf/moe-fp8-weight-reuse`; do not create or push another branch.
- Per-boot env only; do not edit `.env` or `scripts/local.sh`; restore them byte-identical
  (`7afb273d…` / `2da6768c…`).
- Detached restarts; wait for `/health`; never leave the serve half-started.
- Use `free -h` / `MemAvailable`, not `nvidia-smi` for memory.
- Never delete `runs/perf/`, checkpoints, images or worktrees.
- The live serve is shared; restore `35c3eeadf58b` after the tests.

## Handoff prompt (for the Spark agent)

```text
You are the DGX Spark integration/test agent for the TensorFold DeepSeek-V4.1-Flash-1017 kit (2x DGX Spark).
Branch: perf/moe-fp8-weight-reuse
File: docs/perf/moe-fp8-weight-reuse.md
Read that file first and follow it exactly. Use the spark-testing skill.
Start from LOCAL.md §1–§4, §3.27–§3.29; do not redo §3.28 (Engram dedup/prefetch) or §3.29
(FP8 MoE gu stage/occupancy tuning).
Live serve is 35c3eeadf58b (develop d310269); .env and scripts/local.sh must stay byte-identical.
Per-boot env only, detached restarts, boot checks per LOCAL.md §4, restore 35c3eeadf58b at the end.
Commit and push all results to perf/moe-fp8-weight-reuse (same branch); never push develop or another branch.
Report the A/B, the gates, the evidence paths, and the final branch SHA.
```
