# perf/fp8-dense-exl3 — FP8 E4M3 on the five MLA projections (+ `mix_*` if it lands)

Branch: `perf/fp8-dense-exl3` (forked from `perf/next-levers` @ `1cf6922`; `develop` untouched).
Status: **scaffold — implementation + A/B by the Spark agent.**

Read first: `LOCAL.md` §1–§4, §3.27–§3.33; `docs/perf/attention-investigation.md`;
`docs/perf/prefill-profile-next-plan.md`; `runs/perf/next-levers/phase-1/SUMMARY.md`.

## Why this branch

The phase-1 investigation (read-only, `docs/perf/attention-investigation.md`) shows the `attn` bucket is
**not KV decode**. It is `prompt.attention()`: five EXL3 dense projections (**1,394.6 MMAC/row**,
`wq_b` 21.0 of 34.9 a layer), the FP4 sparse core (805.3 MMAC/row), and the indexer on 8/40 layers.
At 128K the time split is ≈ **projections 50 %, sparse core 30–45 %, indexer 10–20 %**; at 8K it is
≈ 60/35/2 %. The KV is already 4.5 bits/element, so FP8 KV would grow it — **no KV branch**.

The biggest remaining lever is **FP8/MXFP8 on the five MLA projections**: ≈15–16 % of prefill, expected
**+3.5–5 % overall at 1.3–1.5×**. The `mix_*` GEMMs add another 10.4 %, so the full FP8-dense scope is
≈**26 %** of prefill — not the 10.4 % the earlier plan assumed for `mix_*` alone. The sparse core and
indexer are separate levers (sparse 2× ≈ +4.5 %; indexer 2× ≈ +2.9 % at 128K only, needs a sub-phase
timer); do not mix them into this branch.

## What to implement

- **Phase A — the five projections:** `wq_a` (5120→1280, replicated), `wkv` (5120→512, replicated),
  `wq_b` (1280→32·512, split by heads), `wo_a` (4 groups), `wo_b` (512←5120). Decode the EXL3 `mul1`
  trellis to fp16, convert to FP8 E4M3 with per-row Cauchy-Schwarz scales, quantize `xh` per row, and
  run `mma.sync m16n8k32`; accumulate fp32; epilogue as the bf16 path.
- **Phase B — `mix_attn` + `mix_ffn`:** only if Phase A lands and the gates pass; same kernel/dispatch;
  expected another ~2–3 %.
- Reuse the FP8 MoE infrastructure: `zig/kernels/cuda/moe_prefill_fp8.cu` / `moe_prefill_fp8.zig`
  (`dq_dispatch`, `cvt.rn.satfinite.e4m3x2.f16x2`, per-row scales, self-check/fallback). The dense
  GEMM is simpler (no routing): decode the weight once per K tile per CTA, reuse across M rows.
- The engine's `linear` path: find the `linear`/`_gemm`/`linear.cubin`/Triton AOT dispatch; add an FP8
  variant and a switch `TF_DS_LINEAR_FP8=1` (default off; unset = the bf16 path). Per-boot env only;
  both ranks; do not edit `.env`/`scripts/local.sh`.
- Keep the first-call self-check against the bf16 `linear`; the output must stay inside the FP8 band
  (`cos >= 0.996`, `rms <= 0.08`); any mismatch/error disarms to bf16 for the process.
- Add `0079-linear-fp8.patch`; update `zig/patches/README.md`.
- `zig build test` (expect the same environment failures as the tree); `bash -n start.sh scripts/*.sh`;
  host compile if a CUDA file is touched. Do not merge to `develop`.

## Test plan (Spark agent)

1. **Preflight (read-only).** Record HEAD, `.env`/`scripts/local.sh` sha256, live image, clocks,
   `CONTEXT=1048576`, `POOL=2236416`, `PARALLEL=4`, `MAX_TOKENS=65536`, `SPILL_GIB=64`; `free -h` and
   `df -h ~` on both Sparks; spill namespaces. The live serve is `35c3eeadf58b`.
2. **Implement Phase A on this branch**, commit/push to `origin/perf/fp8-dense-exl3` (same branch; do
   not create another branch). Build the image on the head: `PREPARE=1 ./start.sh restart` detached;
   boot with the switch **off** first, then **on**.
3. **Boot checks (each boot):** `/health` ok, `warming:false`; both containers Up; both ranks' logs show
   KV `1901 MiB` display / `0` host, pool `2236416`, arena `3053`, `the ranks agreed`, FP8 self-check
   armed; no `memguard`, `stall`, `pair-broken`, `DISABLED`, NCCL timeout, OOM or swap.
4. **A/B on one image**, same salt per boot, spill 64, NCCL bundle, 2,190/2,184 MHz. **Warm control:**
   the first post-build boot is cold; do not use it as the control; run A/B/A or warm it first.
   - cold prefill 8K/32K/64K/128K, 3 reps, `cached=0`:
     ```sh
     PORT=8888 MODEL=deepseek-v4.1-flash python3 -I tools/bench.py --suite prefill \
       --prefill-sizes 8192,32768,65536,131072 --reps 3 --salt "$SALT" --health --metrics \
       --out runs/perf/fp8-dense-exl3/prefill-<off|on>.json
     ```
   - decode/multi 1/2/4, 5 reps; short TTFT 64/100/128, 10 reps;
   - `validate` 8/8, `toolcheck` OK, `needle` CORRECT; `exact` differences recorded (FP8 is not
     bit-exact; do not use identity as the gate);
   - both ranks: KV/pool/arena, MemAvailable minima, memguard/stall/pair-broken/OOM/swap.
5. **Optional attribution:** one `RANK1_PROFILE=2` boot per arm at 128K to confirm the `attn` phase drops.
   `--profile 2` syncs every chunk: use it only for the phase share, not for the A/B tok/s.
6. **Gates:** the `attn` phase drops; overall prefill gain above boot noise; decode/TTFT non-inferior;
   `validate`/`toolcheck`/`needle` pass; self-check armed (`cos >= 0.996`, `rms <= 0.08`); KV 1901/0,
   pool 2236416; no errors. If any gate fails, disarm and reject.
7. **Phase B** only after Phase A passes: add `mix_attn`/`mix_ffn`, same A/B and gates; expected another
   ~2–3 %.
8. **Adopt on this branch only** (no `develop` merge). Commit/push the result to
   `perf/fp8-dense-exl3` (same branch). Restore the live serve to `35c3eeadf58b`:
   `env -u TF_DS_LINEAR_FP8 PREPARE=0 ./start.sh restart`; verify image, `/health`, KV 1901/0, pool
   2236416, arena 3053, `the ranks agreed`, FP8 self-check, `toolcheck`, temp-0 smoke `DEPLOYMENT OK`;
   `.env`/`local.sh` unchanged; no test switch in either container.
9. **Report and LOCAL.md:** write `runs/perf/fp8-dense-exl3/REPORT.md` and `SUMMARY.md` with branch/SHA,
   image, config, A/B table, optional `attn` phase, quality/memory, verdict (adopt/reject/blocked),
   evidence paths, exact commands, deviations. Update `LOCAL.md` §3/§5/§6.2; keep it compact
   (currently 174 lines; fold older detail if needed). Commit/push the report and LOCAL.md to
   `perf/fp8-dense-exl3` (same branch).

## Result delivery (must)

- Stay on `perf/fp8-dense-exl3` for the whole task; do not create another branch for the test.
- Commit the implementation/patch, the evidence (`runs/perf/fp8-dense-exl3/`), `REPORT.md`/`SUMMARY.md`,
  and the `LOCAL.md` update to this branch.
- Push to `origin/perf/fp8-dense-exl3` (the same branch) at the end. Do not push to `develop` or any
  other branch.
- If the test is rejected or blocked, still commit and push the evidence and report to this branch;
  do not discard it.
- Report the final branch SHA and the evidence paths.

## Expected

Phase A: **+3.5–5 %** overall at 1.3–1.5× on the five projections; Phase B `mix_*`: another ~2–3 %.
If the gain is within the pair's boot noise, reject. The `attn` phase is largest at 64K/128K, so the gain
should show there first; a 128K-only gain is suspicious.

## Safety

- One branch per boot sequence; no stacking; no `develop` merge/push. All results go to
  `perf/fp8-dense-exl3`; do not create or push another branch.
- Per-boot env only; do not edit `.env` or `scripts/local.sh`; restore them byte-identical
  (`7afb273d…` / `2da6768c…`).
- Detached restarts; wait for `/health`; never leave the serve half-started.
- Use `free -h` / `MemAvailable`, not `nvidia-smi` for memory.
- Never delete `runs/perf/`, checkpoints, images or worktrees.
- The live serve is shared; restore `35c3eeadf58b` after the tests.

## Handoff prompt (for the Spark agent)

```text
You are the DGX Spark integration/test agent for the TensorFold DeepSeek-V4.1-Flash-1017 kit (2x DGX Spark).
Branch: perf/fp8-dense-exl3
File: docs/perf/fp8-dense-exl3.md
Read that file first and follow it exactly. Use the spark-testing skill.
Start from LOCAL.md §1–§4, §3.27–§3.33; do not redo §3.28 (Engram dedup/prefetch), §3.29 (FP8 MoE
gu stage/occupancy), §3.30 (96-row wide tile), §3.31 (attention/KV), §3.32 (trellis reuse), or §3.33
(forced draft depth).
Live serve is 35c3eeadf58b (develop d310269); .env and scripts/local.sh must stay byte-identical.
Per-boot env only, detached restarts, boot checks per LOCAL.md §4, restore 35c3eeadf58b at the end.
Commit and push all results to perf/fp8-dense-exl3 (same branch); never push develop or another branch.
Report the A/B, the gates, the evidence paths, and the final branch SHA.
```
