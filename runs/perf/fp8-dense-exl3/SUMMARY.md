# FP8 dense (EXL3 MLA projections) — SUMMARY

**Verdict: BLOCKED — no FP8 dense path exists to switch on; the fused kernel is the work.** No build, no
boot, no patch; the live serve stayed on `35c3eeadf58b` (preflight only). `.env` `7afb273d…` /
`scripts/local.sh` `2da6768c…` unchanged.

- The five projections run `weights.Linear` → `exl3_prefill.matmul` → AOT Triton `_gemm` with **X/W fp16,
  H bf16, SVH fp16** and a fused post-Hadamard + `svh`. The kit's `aot.json` has **no FP8 `_gemm`**; the
  `cublaslt.zig` binding is **bf16-only**; the only FP8 MMA in the engine is the routed-MoE kernel
  (`moe_prefill_fp8`). `grep e4m3|fp8` over `zig/src/families/dsv41` + `zig/kernels/cuda` finds no dense
  linear.
- Phase A therefore needs a **new fused dense FP8 GEMM** (~350–400 lines): E4M3 A/B with per-row `sa` and
  per-column `sw` scales, `sw` applied **before** the 128-point post-Hadamard, `sa`/`svh` after; accumulate
  f32; reuse `dq_dispatch` (trellis→E4M3) and `had_ff_post` from the MoE kernel; first-call self-check vs
  bf16 (cos ≥ 0.996, rms ≤ 0.08) with disarm. Estimated **5–6 h, 3–5 image builds**: not attempted this
  session over a shared serve.
- **cuBLASLt is not a shortcut:** it cannot fuse the post-Hadamard, so the output must round-trip fp32 —
  `[4096, 16384]` = 268 MB written + read for `wq_b` alone per call ⇒ net slower on the shape that is 60 %
  of the projection MACs.
- Expected if implemented: the projections are ≈15–16 % of prefill (LOCAL §3.31), so 1.3–1.5× on them is
  **+3.5–5 %** overall, showing first at 64K/128K. Band precedent: MoE FP8 on the same `mul1` trellis
  measured cos 0.9994–0.9996, rms 3.0–3.4e-2.

Preflight: `HEAD a54a61c`, live `35c3eeadf58b` both ranks, KV 1901/0, pool 2236416, arena 3053, ranks
agreed, 2190/2184 MHz, MemAvailable 9.4/9.9 GiB, disk 2.6 TB/250 GB, no `TF_DS_LINEAR_FP8`.

Full design, integration points, risks and the recommended next-session order: `REPORT.md`.
