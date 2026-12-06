# Phase 2 — sequential trellis reuse — SUMMARY

**Verdict: BLOCKED (no 2-CTA realisation).** No image built, no boot; the serve stayed on `35c3eeadf58b`
throughout. `.env` `7afb273d…` / `scripts/local.sh` `2da6768c…` unchanged.

1. **Premise wrong:** 0078 assumed `4096×6/256 ≈ 96` rows/expert; the model has **384** routed experts →
   **64 rows/expert** (Poisson, σ 8), `P(n>96) = 7.4e-5`. 96-row tiles only padded the ~47 % of experts
   under 64 rows; ~47 % have a second item, whose tail averages ~6 rows and pays a full decode for one
   `m16` MMA tile → gu traffic ≈ 1.47× minimum (32 % of it tails).
2. **Register proof:** accumulator floats/thread = MT×128/256 = MT/2 per matrix (MT total for gate+up).
   MT=64 → 64 floats, **126–128 regs** (2 CTAs = the 128-reg budget). MT=96 → 96 floats,
   **229–243 regs** → 1 CTA (measured, 0078). A 64+32 sequential item keeps both groups' accumulators
   live across the k-loop → the same 6 tiles → 1 CTA. Full decoded trellis = 2×5120×128 B = 1.31 MB,
   ≫ 228 KB smem, so it cannot be staged instead; per-k staging needs the 6-tile accumulator anyway.
3. **Not attempted:** the specified kernel would re-create 0078 (measured −1.9…−3.3 %, §3.30) under a new
   switch — a forbidden redo. The only untested designs are a smem-resident accumulator and FP16
   accumulate (both multi-day, both a numerics change); written up in
   `docs/perf/trellis-reuse-feasibility.md`.

Files: `docs/perf/trellis-reuse-feasibility.md`, `registers.txt` (ptxas lines), `expert-row-model.txt`
(the Poisson histogram + register arithmetic).
