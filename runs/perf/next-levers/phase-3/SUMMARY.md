# Phase 3 — single-stream decode speculation — SUMMARY

**Verdict: REJECTED (flat-to-worse).** Env-only A/B/A, no build, no patch. `.env` `7afb273d…` /
`scripts/local.sh` `2da6768c…` unchanged; serve restored to **`35c3eeadf58b`** on both ranks, no switch left.

The lever is not rows (single-stream rounds are 2.2 rows, far under the 16-row kernels) but the draft
depth the policy verifies. `TF_DS_FIX_K=K` (the engine's measurement switch) forces K drafts/round by
feeding the round loop survival 1.0 for the first K.

| arm | C1 | m1 | m2 | m4 | vs baseline (C1/C2/C4/m4) |
|---|---:|---:|---:|---:|---|
| baseline (A1/A2/A3 mean) | 59.96 | 60.44 | 86.30 | 119.52 | — |
| K=2 | 59.98 | 58.36 | 80.57 | 109.11 | −0.0/−3.4/−6.6/−8.7 % |
| K=3 | 57.44 | 56.26 | 78.59 | 99.08 | −4.2/−6.9/−8.9/−17.1 % |
| K=4 | 57.50 | 55.78 | 76.47 | 86.51 | −4.1/−7.7/−11.4/−27.6 % |
| K=5 | 56.93 | 55.70 | 65.84 | 90.30 | −5.1/−7.8/−23.7/−24.4 % |
| A3 (live image, closing) | 58.72 | 61.01 | 86.02 | 118.02 | — |

Why: the adaptive policy already runs 1.23–1.26 drafts/round, keeps 67 %, and converts them into
1.83 tokens/round for a ~30 ms round (60 tok/s at C1). At 67 % survival the marginal draft costs its
round time; the 5-deep expected 3.1 tokens arrive in ~52 ms — no better. `TF_DS_FIX_K` is not a clean
depth knob (1.0 chances also shrink the allocator's windows: K=4/5 verify only 0.75–0.79 drafts/round),
so the arms measure that policy as a whole — all at or below adaptive. TTFT unchanged (±10 ms noise).

Gates on the restored image: validate 8/8 concurrent==solo, toolcheck OK, needle 125,573 tok CORRECT
(47.81 s), KV 1901/0, pool 2236416, arena 3053, MemAvailable 10.3/10.6 GiB, 0 errors both ranks.

Images: arms on the branch image `ff98665cab9b` (0077/0078 present, both default off — decode path
identical), closing control and restore on `35c3eeadf58b`. The A/B is within one image; the two baselines
agree within the 2–6 % multi-stream boot noise.

Evidence: `REPORT.md`, `run_arm.sh`, one directory per arm (`decode.json`, `ttft.json`,
`metrics-{before,after}.txt`, `boot.txt`, `rank0.log`, `rank1.log`, `errors.txt`), gates in
`A2-base/` and `A3-live/`.
