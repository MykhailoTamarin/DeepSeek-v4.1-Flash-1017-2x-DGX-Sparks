# FP8 dense (EXL3 MLA projections) — BLOCKED: no FP8 dense path exists; kernel is the work

Branch `perf/fp8-dense-exl3` @ `a54a61c`. **No image built, no boot, no patch, no switch.** The live serve was
not touched (still `35c3eeadf58b`, 10 min preflight only). `.env` `7afb273d…` / `scripts/local.sh` `2da6768c…`
unchanged. This report is the preflight + the reason it is blocked + the exact implementation plan.

## Verdict

**Blocked, not rejected.** Phase A needs a **new fused FP8 GEMM kernel** (there is nothing to switch on),
and a correct + fast one is a 5–6 h kernel project with 3–5 image builds — not a session deliverable over a
shared serve. A cuBLASLt shortcut exists but loses the fused post-Hadamard and therefore most of the win.
No A/B was run because there is no second arm.

## Why: the engine has no FP8 dense path

| Piece | What exists | Can it run FP8? |
|---|---|---|
| Prompt dense GEMM | `tri_markov.matmul` → AOT Triton `_gemm` (9 captured shapes, **X fp16, W fp16, H bf16, SVH fp16, OUT bf16/fp32**, BM 128, BK 32, GROUP 8, fused post-Hadamard + `svh`) | **no** — cubin dtypes are fixed; the kit's `aot.json` has no FP8 `_gemm` |
| Weight prep | `exl3_prefill.unpack` (`unpack_kernelILi{k2}ELi2E`, trellis → fp16 `W[K,N]`) | produces fp16 only |
| Input prep | `exl3_prefill.rotIn` (`rot_in_kernel`, `((x·suh)H)/√128` → fp16) | fp16 only |
| cuBLASLt binding | `cublaslt.zig` — **bf16-only** `linearBias` (vision tower), 10 symbols | would need E4M3 descriptors, FP8 heuristic, epilogue |
| Only FP8 MMA code | `moe_prefill_fp8.{cu,cuh,zig}` — routed-expert 64-row items, gate+up fused with silu, expert tables | expert shapes only, not a plain GEMM |

`grep -rl 'e4m3|fp8' zig/src/families/dsv41 zig/kernels/cuda` returns the MoE kernel, `exl3_experts`,
`tri_attn` (FP4 KV) and `round`/`config` — **no dense linear**. The five projections are all `weights.Linear`
→ `exl3_prefill.matmul` (`prompt.zig` `mmRows`, m > 128 → `exl3_prefill.matmul`).

## What Phase A requires (the plan)

The math is clean: with `x = sa[m]·xq`, `w = sw[n]·wq` (scales constant over K),
`raw[m,n] = Σ_k xq·wq` and the result is `H(raw · sw)/√128 · sa[m] · svh[n]`. The weight scale must be
applied **before** the 128-point post-Hadamard (`sw` is per output column and H mixes columns); `sa` and
`svh` commute with it. That is exactly the chain `_gemm` runs today, so the self-check can be a 1:1
comparison with the bf16 path.

1. **Kernel `dense_fp8_gemm`** (new `zig/kernels/cuda/dense_fp8.cu`, ~350–400 lines):
   - A tile 128 rows × 32-K, 8 warps, 4-stage `cp.async` (the `_gemm` shape);
   - A `E4M3 [M,K]` (row-major) from `xq`, per-row `sa[M]`;
   - B `E4M3 [K,N]` from `wq`, per-column `sw[N]`; decode the trellis **directly** (reuse
     `dq_dispatch<KG,kCbMcg>` and the dense `unpack` layout — better than unpack→fp16→quantize, which costs
     ~70 MB writes per layer-chunk);
   - `mma.sync m16n8k32` f32 accumulate, N in 128-column blocks;
   - **fused epilogue**: `raw·sw` → `had_ff_post` (already exists, `moe_prefill_fp8.cuh:136`, the same
     128-point H + `svh`) → `·sa[m]` → bf16/fp32.
2. **Quantize A**: one kernel `xq,sa = quant_rows(xh)` (max-abs or the MoE's Cauchy-Schwarz; E4M3, scale
   `max/448`). ~30 lines; can be fused into `rot_in`'s epilogue.
3. **Workspace**: `exl3_prefill.Workspace` gains `xq` (M·K B) and `wq` (K·N B) plus `sa[M]`, `sw[N]`.
4. **Dispatch**: `exl3_prefill.matmul` branches on `TF_DS_LINEAR_FP8`; `prompt.zig` needs no change.
5. **Self-check / disarm**: mirror `moe_prefill_fp8.zig` (`armed_state`, first-call compare vs bf16,
   cos ≥ 0.996 / rms ≤ 0.08, disarm on any error). Store a bf16 reference of the first call only.
6. **Patch** `0079-linear-fp8.patch` + `zig/patches/README.md` row; host compile
   (`nvcc -arch=sm_121a -Xptxas -v`, 0 spills, smem ≤ 50,176 B for 2 CTAs/SM); `zig build test`;
   `bash -n start.sh scripts/*.sh`.

### Why cuBLASLt is not a shortcut

`libcublasLt` 13.3 has `CUDA_R_8F_E4M3` and the VEC scale modes, so a plain FP8 GEMM is callable. But it
cannot apply the **post-Hadamard** (the `_gemm` epilogue), so the output must be written fp32 and post-processed
by a second kernel: for `wq_b` that is `[4096, 16384]` fp32 = **268 MB written + 268 MB read per call**;
across 40 layers ≈ 10 ms/chunk of extra traffic — a large part of a +3.5–5 % target. The per-row/col scales
also have to be folded in that epilogue (after the Hadamard for `sw`). It also needs 6 new
`cublasLtMatmulDesc*` attributes/two new symbols in the binding. Native fused kernel is the right design.

## Expected numbers (why the branch is still worth a session)

- Phase 1 (LOCAL §3.31): the five projections are **1,394.6 MMAC/row**, ≈**15–16 %** of prefill by time,
  achieving ~28–40 TFLOPS effective bf16. FP8 E4M3 on the same MMA shape is ~2× peak, so 1.3–1.5× on the
  GEMM is plausible → **+3.5–5 %** overall, +5–7 % at 64K/128K where `attn` is largest.
- Band: the MoE FP8 path on the same `mul1` trellis measured cos 0.9994–0.9996, rms 3.0–3.4e-2 on real
  layers; the dense gate (cos ≥ 0.996, rms ≤ 0.08) is looser. `exact` will differ (FP8 is not bit-exact) —
  record, do not gate on identity.
- Risks, in order: (1) a first kernel without the 4-stage pipeline is **slower** than the tuned Triton bf16
  GEMM — the A/B would then measure the implementation, not the lever; (2) the `sw`-before-Hadamard ordering;
  (3) `wq_b`'s N=16384 makes the epilogue/tile count large; (4) self-check disarms on any mismatch, which
  masks a wrong-but-fast kernel (correctly, but it costs a boot cycle to see it).

## Effort estimate

| Step | Time |
|---|---|
| kernel + quantize + dispatch + self-check (first compile) | 2–3 h |
| fix compile / mangled names / smem / registers (2–3 builds) | 1–1.5 h |
| numeric self-check on real weights (boot cycles) | 1 h |
| A/B (warm control, 4 arms like §3.26) + gates | 1 h |
| report + LOCAL | 0.5 h |

## Preflight (this session, read-only)

| Item | Value |
|---|---|
| HEAD | `a54a61c docs: fp8 dense exl3 branch plan + agent instructions` |
| `.env` / `scripts/local.sh` sha256 | `7afb273db02c…92bad` / `2da6768c9e19…1f32` (as expected) |
| Live image | `tensorfold-dsv41:exl3-tp2-35c3eeadf58b`, both ranks Up; `TF_DS_LINEAR_FP8` absent |
| Boot state | KV **1901 MiB display / 0 host**, pool **2236416**, arena **3053**, `the ranks agreed`, loaded 32.3 s |
| Clocks | 2190 MHz head / 2184 MHz worker |
| Config | `CONTEXT=1048576 POOL=2236416 PARALLEL=4 MAX_TOKENS=65536 SPILL_GIB=64` (`.env` untouched) |
| MemAvailable / disk | 9.4 GiB head, 9.9 GiB worker; 2.6 TB free head, 250 GB worker |
| Spill namespaces (observed) | head `34b04fc89f27a5be`, `c645c99e217b8947`; worker `7d1989dbef774548`, `566e0408068d2ffc` (the `ff98665cab9b` pair + the `35c3eeadf58b` pair; `keep_builds=1`) |
| `/health` | ok, `warming:false`, pair not stalled/broken |

## Recommended next session

1. Start from `LOCAL.md` §3.31 and this file; open `moe_prefill_fp8.cuh` as the reference (`dq_dispatch`,
   `had_ff_post`, the 3-stage pipeline, the self-check in `moe_prefill_fp8.zig`).
2. Land the kernel behind `TF_DS_LINEAR_FP8` **off**, host-compile, then boot it on for one 8K prompt and read
   the self-check line before any A/B. Then the §3.26 A/B pattern (same image, warm control, salt per boot).
3. If the first kernel is slower, the fallback lever inside this same scope is `wq_b` alone (21.0 of 34.9
   MMAC per layer, the single biggest GEMM) — prove the kernel on that shape before the other four.
4. Do not merge to `develop`; the branch is the adoption point.

## Commands used (preflight)

```bash
git rev-parse --short HEAD; sha256sum .env scripts/local.sh
docker ps --format '{{.Names}} {{.Image}} {{.Status}}'
ssh ASUS-Ascent-GX10 "docker ps --format '{{.Names}} {{.Image}} {{.Status}}'"
nvidia-smi --query-gpu=clocks.sm,clocks.mem --format=csv,noheader
free -h; df -h ~            # and the same over ssh
docker logs dsv41-1017-exl3-tf 2>&1 | grep -E 'KV caches|pool |loaded in|the ranks agreed'
docker exec dsv41-1017-exl3-tf sh -c 'env | grep TF_DS_LINEAR_FP8'
python3 - <<'EOF'  # the kit's _gemm dtypes and the only FP8 files
import json;d=json.load(open('/home/administrator/.cache/huggingface/tensorfold-dsv41/kit-abe07c7d/kit/aot/aot.json'))
print(sorted({tuple((p['name'],p['type']) for p in k['params']) for k in d['kernels'] if k['fn']=='_gemm'}))
EOF
```
