# perf/moe-fp8-weight-reuse — SUMMARY

**Verdict: REJECTED — 96-row gu tile is 1.9–3.3 % slower.** `0078` (`TF_DS_MOE_FP8_WIDE=1`) builds one
96-row gate+up item per 96-row expert (one trellis decode instead of two), numerically **bit-identical**
(self-check `cos 0.999551/0.999671`, `rms 3.0/2.8e-2`; `exact` 44/0 errors/0 failed).

- **A/B/A, cold prefill tok/s (medians of 3), 8K/32K/64K/128K:** off **2,699/2,926/2,955/2,699**;
  on **2,605/2,850/2,871/2,642**; off2 **2,689/2,914/2,949/2,688**. Wide vs mean(off, off2):
  **−3.3/−2.4/−2.8/−1.9 %** (OFF↔OFF spread 0.2–0.4 %).
- **Why:** 6 × 16-row accumulators = 96 floats/thread, so the wide kernel runs at 236–243 registers and
  **1 CTA/SM** (the 2-CTA budget is 128). Halving the CTA count costs more than halving the trellis reads.
  The served 64-row tile remains the optimum; a weight cut needs a smaller accumulator footprint.
- Decode/TTFT unchanged (ranges are boot noise); gates `validate` 8/8, `toolcheck` OK, `needle` CORRECT,
  KV 1901/0, pool 2236416, arena 3053, 0 errors both ranks.

Image `ff98665cab9b`; branch `perf/moe-fp8-weight-reuse` @ `90d7471`; evidence
`runs/perf/moe-fp8-weight-reuse/`; live serve restored to `35c3eeadf58b` (29.5 s, toolcheck OK, smoke
`DEPLOYMENT OK`, `.env`/`local.sh` unchanged).

Next (separate branch): single-stream decode speculation/round rows — at one active request rounds are
~2 rows, well under the 16-row gate; no `PARALLEL` change.
