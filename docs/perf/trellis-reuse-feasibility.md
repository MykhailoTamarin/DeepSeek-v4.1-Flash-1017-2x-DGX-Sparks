# Phase 2 — sequential trellis reuse: **BLOCKED** (no 2-CTA realisation exists)

Branch `perf/next-levers` @ `6dd4da6`. Plan: `docs/perf/next-levers.md` §Phase 2. **No image built, no boot**
— the specified design cannot meet its own constraint, and the one realisation that does (0078) is already
measured slower. Evidence: `runs/perf/next-levers/phase-2/`; the 0078 numbers are
`runs/perf/moe-fp8-weight-reuse/REPORT.md` (§3.30).

## The premise is wrong: an expert has 64 rows, not 96

0078's premise was `4096 × 6 / 256 ≈ 96` rows per routed expert. This model has **384** routed experts
(`config.json` `n_routed_experts=384`; `config.zig:265` asserts `c.experts == 384`) and `top_k=6`, so a
4,096-row pass assigns `4096 × 6 = 24,576` slots → **64 rows per expert on average**, Poisson-shaped
(σ ≈ 8). `P(n > 96) < 1e-4`: essentially **no expert has 96 rows**. The 96-row tile therefore padded the
~half of experts below 64 up to 96 rows, which is why it lost occupancy *and* did more MMA.

Per-expert shape: ≈50 % of experts have `n > 64`, and their **second item averages ~6 rows** (Poisson
tail), yet pays a full 64-row tile: a full trellis read and decode for one `m16` tile of MMA
(`if (mb < mblocks)` already skips the empty MMA; the decode is unconditional). So the gu weight traffic
is ≈ **1.5× the minimum**, and ~⅓ of it is spent on ~6-row tails.

## Why "64-row accumulators + one decode" is impossible

`gu_unit_fp8` accumulates in registers: `FragC cg[MT/16][2]` and `cu[...]`, 4 floats per fragment, so
**accumulator floats per thread = MT × 128 / 256 = MT/2** per matrix, MT total for gate+up.

| shape | accumulator floats/thread | measured registers (`host_compile.log`, sm_121a) | CTAs/SM |
|---|---:|---:|---:|
| MT=64 (served) | 64 | **126–128** | **2** (65,536 / (128·256) = 2.0) |
| MT=96 (0078) | 96 | **229–243** (K=2 236, K=3 229, K=4 234, K=5 243) | **1** |

The 2-CTA budget is **128 regs/thread**; the MT=64 shape already spends ~64 of them on non-accumulator
state. Any scheme that keeps one 64-row accumulator *and* the 32-row tail's accumulator live across the
k-loop needs 4+2 = 6 tiles = **96 accumulator floats**, i.e. exactly the MT=96 register footprint
(160+ before the compiler's other state). That is 0078, measured at 1 CTA/SM and **1.9–3.3 % slower**
(§3.30). The plan's "keeps the 64-row accumulator footprint" and "occupancy stays 2 CTA/SM" cannot both
hold for a single decode.

Staging the decoded trellis instead of the accumulators does not help either:

- one expert's gate+up trellis decoded to E4M3 is `2 × 5120 × 128 B = 1.31 MB` ≫ 228 KB smem/SM;
- per-k-block staging only shares the decode if the k-loop is *inside* the two row groups, which is the
  6-tile accumulator above;
- a second pass over the same expert re-reads the trellis from L2 in the current code anyway (the two
  items are adjacent in the work list and land in the same 32-item slab), so "read once from HBM" is
  already approximately true — the 0078 loss shows the remaining decode bytes are not the binding cost
  at 1 CTA.

## What was NOT done, and why

No `0079` patch was written. Writing the specified 64+32 sequential kernel would reproduce the 6-tile
register footprint (the 0078 measurement, −1.9…−3.3 %) under a new switch — a redo of a rejected trial,
which `LOCAL.md` §3.30 and the program's "do not redo" rule forbid. A/B on the live image was not run
because the only arm it could test is the already-rejected 1-CTA shape.

## The two designs that could work (future branch, needs approval)

1. **Smem-resident accumulator**: accumulate the whole MT=96 tile in the epilogue's own 52 KB smem tile
   (LDS+MMA+STS per fragment) instead of registers → ~72 regs, 2 CTAs/SM, one decode per expert, no tail
   padding. Unknown: the smem round-trip latency per `k32` (12 dependent accesses) against a kernel
   measured as bandwidth-bound.
2. **FP16 accumulate** (`mma...f16.e4m3.e4m3.f16`): 96 rows in 48 floats → 2 CTAs. Numerics change:
   K=5120 in fp16 accumulation is well outside the served bf16-exact path; the FP8 self-check band
   (rms ≤ 0.08) would have to be re-established, and `exact` would move.

Either is a multi-day kernel change, not a phase of this program. The measurable prize, if it works, is
larger than the plan assumed: gu weight traffic −33 % (~⅓ of it is ~6-row tails), so a 2-CTA single-decode
tile could plausibly give the plan's −10 % moe (+2.6–3.3 % prefill) — but the 0078 data says the decode
saving alone (−33 %) is worth less than the occupancy it cost (−1.9…−3.3 %), so the win depends entirely
on keeping 2 CTAs.

## Reproduction (read-only)

```bash
git clone --depth 1 --branch deepseek-v41-zig https://github.com/bertholomus/TensorFold.git /tmp/tf
mkdir /tmp/tf79 && cp -a /tmp/tf/. /tmp/tf79 && cd /tmp/tf79
for p in <kit>/zig/patches/*.patch; do git apply "$p" || exit 1; done    # 0001…0078
grep -n 'routed slots are' <kit>/runs/perf/moe-fp8-weight-reuse/REPORT.md   # the 256 divisor
python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["text_config"]["n_routed_experts"])' \
  ~/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1017/snapshots/*/config.json   # 384
grep -A2 'gu_kernel_fp8ILi5ELi64ELi3' <kit>/runs/perf/moe-fp8-weight-reuse/host_compile.log  # 128 regs
grep -A2 'gu_kernel_fp8ILi5ELi96ELi2' <kit>/runs/perf/moe-fp8-weight-reuse/host_compile.log  # 243 regs
```
