# perf/next-levers-2 — FP8 dense kernel → sparse core/indexer (5 h window)

Branch: `perf/next-levers-2` (forked from `perf/fp8-dense-exl3` @ `19d71cb`; `develop` untouched).
Status: **program — Phase A is the priority; Phase B is the stretch; 5 h window.**

**Runtime:** the agent runs on the Spark head; repo `/home/administrator/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks`;
use the local repo and Docker; the worker is reached by `./start.sh`; do not run from the Pi.

Read first: `LOCAL.md` §1–§4, §3.27–§3.34; `docs/perf/fp8-dense-exl3.md`;
`runs/perf/fp8-dense-exl3/REPORT.md`; `docs/perf/attention-investigation.md`;
`docs/perf/prefill-profile-next-plan.md`.

**Do NOT redo:** §3.28 Engram dedup/prefetch, §3.29 FP8 MoE `gu` stage/occupancy, §3.30 96-row wide
tile, §3.31 attention/KV, §3.32 trellis reuse, §3.33 forced draft depth, §3.34 FP8 dense blocked.
The live serve is `35c3eeadf58b`; `.env`/`scripts/local.sh` byte-identical (`7afb273d…`/`2da6768c…`).
Per-boot env only, detached restarts, boot checks per `LOCAL.md` §4, restore `35c3eeadf58b` after
**each** phase. No `develop` or other branch.

## 5 h window

- **Phase A first — FP8 dense kernel (~5–6 h):** the biggest lever; expected **+3.5–5 %**.
- **Phase B only if Phase A is done/blocked early — sparse core/indexer:** sub-phase timer first;
  expected sparse 2× ≈ **+4.5 %**, indexer 2× ≈ **+2.9 %** at 128K only.
- Stop, restore, commit after each phase; no stacking. If Phase A is not finished by the 5 h mark,
  stop and report.
- If Phase A is blocked early, start Phase B's **sub-phase timer**; do not start a kernel rewrite
  without the timer.

## Phase A — FP8 dense kernel (priority)

The FP8 dense branch (`perf/fp8-dense-exl3` @ `19d71cb`) is **blocked, not rejected**: there is no FP8
dense path to switch on. The five MLA projections run the AOT Triton bf16 `_gemm` (X/W fp16, H bf16,
SVH fp16, fused post-Hadamard + `svh`); the kit has no FP8 `_gemm`, the `cublaslt.zig` binding is
bf16-only, and the only FP8 MMA is the routed-MoE kernel.

The design is in `runs/perf/fp8-dense-exl3/REPORT.md`. Implement it:

1. **Start with `wq_b` alone** (21.0 of 34.9 MMAC per layer; the biggest GEMM). A new fused
   `dense_fp8_gemm` (`zig/kernels/cuda/dense_fp8.cu`, ~350–400 lines): E4M3 A/B with per-row `sa` and
   per-column `sw`, `sw` applied **before** the 128-point post-Hadamard, `sa`/`svh` after; f32
   accumulate; reuse `dq_dispatch<KG,kCbMcg>` (trellis→E4M3) and `had_ff_post` from
   `moe_prefill_fp8.cuh`; A tile 128 rows × 32-K, 8 warps, 4-stage `cp.async`.
2. **Quantize A:** `xq,sa = quant_rows(xh)` (max-abs or Cauchy-Schwarz, E4M3, `max/448`); fuse into
   `rot_in`'s epilogue if easy.
3. **Workspace:** `exl3_prefill.Workspace` gains `xq`, `wq`, `sa`, `sw`.
4. **Dispatch:** `exl3_prefill.matmul` branches on `TF_DS_LINEAR_FP8` (default off); `prompt.zig`
   needs no change.
5. **Self-check/disarm:** mirror `moe_prefill_fp8.zig` (first-call compare vs bf16; `cos >= 0.996`,
   `rms <= 0.08`; disarm on any error).
6. **Patch** `0079-linear-fp8.patch` + `zig/patches/README.md`; host compile (`nvcc -arch=sm_121a
   -Xptxas -v`, 0 spills, smem ≤ 50,176 B for 2 CTAs/SM); `zig build test`; `bash -n`.
7. **Boot:** host-compile, then boot the switch **off**, then **on**; read the self-check line before
   any A/B. If the first kernel is slower, fall back to `wq_b` alone; then add the other four
   (`wq_a`, `wkv`, `wo_a`, `wo_b`). Do not add `mix_*` in this run.
8. **A/B:** one image, same salt, warm control (first post-build boot cold), prefill 8K/32K/64K/128K,
   3 reps, `cached=0`; decode/multi 1/2/4, 5 reps; TTFT 64/100/128, 10 reps; `validate` 8/8,
   `toolcheck` OK, `needle` CORRECT; self-check armed; KV 1901/0, pool 2236416; no
   memguard/stall/pair-broken/OOM/swap.
9. **Gates:** the `attn` phase drops; overall prefill gain above boot noise; decode/TTFT
   non-inferior; quality passes; no errors. If flat/slower, disarm and reject.
10. **Adopt on this branch only**; restore `35c3eeadf58b`; update `LOCAL.md` §3/§5/§6.2; evidence
    `runs/perf/next-levers-2/phase-a/`; `REPORT.md`/`SUMMARY.md`; commit/push.

Expected: **+3.5–5 %** at 1.3–1.5× on the five projections, showing first at 64K/128K. Effort 5–6 h,
3–5 builds. If the kernel is not finished by the 5 h mark, stop and report; do not start Phase B
with a half-built kernel.

## Phase B — sparse core/indexer (stretch)

Only if Phase A is done/blocked and the serve is restored. **Start with the sub-phase timer**, not a
kernel rewrite: the decode path has `a_in/a_q/a_idx/a_core/a_woa`; the prompt path does not. Add the
prompt sub-phase timer (`0080-prompt-subphase-timer.patch`), boot once, and measure the split at
8K/64K/128K with `RANK1_PROFILE=2` (or the engine's timer).

Then decide:

- **Sparse core:** `tri_attn.zig`; FP4 KV; 640 keys always; `HB=16`; REG 255 → 2 CTAs/SM; 12.5 %
  warp occupancy; the SASS is 64 HMMA vs ~1,760 dequant/softmax ops; the nibble unpack is done twice
  per rank per row and the compressed KV is replicated (same key dequantized 4× across the pair).
  A 2× sparse-core rewrite is worth ≈ **+4.5 %** overall; high effort.
- **Indexer:** `tri_index.zig`; 1-warp CTAs; 8/40 layers; 128K = 4,096×2,048 CTAs per index layer per
  chunk; a 2× indexer is ≈ **+2.9 %** at 128K only; needs the timer first.
- A/B the timer (no kernel change) first; only then decide whether to write a kernel. If the timer
  shows the sparse core/indexer is not worth it, report and stop.
- Update `LOCAL.md` §3/§5/§6.2; evidence `runs/perf/next-levers-2/phase-b/`; `REPORT.md`/`SUMMARY.md`;
  commit/push.

## Stop conditions

- Phase A not finished by 5 h → stop, restore, report.
- Phase A blocked early → try the `wq_b` fallback; if still blocked, start Phase B's sub-phase timer;
  do not start a kernel rewrite without the timer.
- Phase B timer shows the sparse core/indexer is not worth it → report and stop.
- Any boot fails, memguard/stall/pair-broken/OOM → stop and restore.

## Delivery (must)

- Stay on `perf/next-levers-2` for the whole program; do not create another branch for the phases.
- Commit each phase's implementation/patch, evidence, `REPORT.md`/`SUMMARY.md`, and the `LOCAL.md`
  update to this branch; push to `origin/perf/next-levers-2` after each phase.
- Do not push to `develop` or any other branch.
- If a phase is rejected or blocked, still commit/push its evidence and report; do not discard it.
- Report each phase's A/B, gates, evidence paths, and the final branch SHA.

## Safety

- One phase per boot sequence; no stacking; per-boot env; detached restarts; wait for `/health`.
- Restore `35c3eeadf58b` after every phase; `.env`/`scripts/local.sh` byte-identical; no test switches
  left in either container.
- Use `free -h` / `MemAvailable`, not `nvidia-smi` for memory.
- Never delete `runs/perf/`, checkpoints, images or worktrees.
- The live serve is shared; restore it after the tests.

## Handoff prompt (for the Spark agent)

```text
You are the DGX Spark integration/test agent for the TensorFold DeepSeek-V4.1-Flash-1017 kit (2x DGX Spark).
Branch: perf/next-levers-2
File: docs/perf/next-levers-2.md
Read that file first and follow it exactly. You are running on the Spark head; use the local repo and
Docker; the worker is reached by `./start.sh`; do not run from the Pi.
Start from LOCAL.md §1–§4, §3.27–§3.34; do not redo §3.28–§3.34.
Live serve is 35c3eeadf58b (develop d310269); .env and scripts/local.sh must stay byte-identical.
Per-boot env only, detached restarts, boot checks per LOCAL.md §4, restore 35c3eeadf58b after each phase.
Commit and push each phase's results to perf/next-levers-2 (same branch); never push develop or another branch.
Report each phase's A/B, gates, evidence paths, and the final branch SHA.
```
