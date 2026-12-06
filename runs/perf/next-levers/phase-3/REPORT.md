# Phase 3 — single-stream decode speculation / round rows: **REJECTED (flat-to-worse)**

Branch `perf/next-levers` @ `0dfd812`. Plan: `docs/perf/next-levers.md` §Phase 3. Image: the branch image
`tensorfold-dsv41:exl3-tp2-ff98665cab9b` (0077/0078 present, **both default off**) for the arms; the closing
control and the restored serve are on **`35c3eeadf58b`** (`develop d310269`). `.env` sha256 `7afb273d…`,
`scripts/local.sh` sha256 `2da6768c…` unchanged; no `TF_DS_FIX_K`/`TF_DS_ROUND_MS` left in either container.

## What was tested

The plan's premise is that a single stream's rounds are short of the 16-row gate. Measured live: they are
not near it, and the lever is not rows but **how many drafts the policy verifies**. `TF_DS_FIX_K=K` is the
engine's own measurement switch (`native.zig:284`, `lanes.zig:530/1376`): it feeds the round loop
probabilities 1.0 for the first K drafts, so the loop's expected-value rule (`draft.chooseK`, cost table
`ROUND_MS` + `DRAFT_MS`) verifies K drafts a round instead of choosing K from the confidences. Env-only,
per boot, both ranks; no build.

Arms: baseline (unset), K = 2, 3, 4, 5, then baseline again on the branch image, then the live-image
control. Every boot: `LIVE`, `/health` `warming:false`, `pair.stalled/broken:false`; 5 reps × 256 tokens
C1/C2/C4, 10 reps × 64/100/128 TTFT; metrics deltas from `mtp_drafted/accepted_total` and
`decode_rounds_total`.

## A/B/A results (medians; tok/s; TTFT in ms)

| arm | image | C1 | m1 | m2 | m4 | TTFT 64/100/128 | k/round | tok/round | accept |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|
| A1 baseline | `ff98665cab9b` | 59.70 | 60.69 | 89.13 | 119.92 | 196/241/256 | 1.23 | 1.82 | 66.9 % |
| **K=2** | `ff98665cab9b` | 59.98 | 58.36 | 80.57 | 109.11 | 199/239/254 | 1.55 | 1.81 | 52.1 % |
| **K=3** | `ff98665cab9b` | 57.44 | 56.26 | 78.59 | 99.08 | 199/242/257 | 1.33 | 1.66 | 49.3 % |
| **K=4** | `ff98665cab9b` | 57.50 | 55.78 | 76.47 | 86.51 | 195/249/259 | 0.79 | 1.38 | 47.3 % |
| **K=5** | `ff98665cab9b` | 56.93 | 55.70 | 65.84 | 90.30 | 195/243/256 | 0.75 | 1.36 | 47.5 % |
| A2 baseline | `ff98665cab9b` | 61.47 | 59.63 | 83.76 | 120.63 | 202/235/255 | 1.26 | 1.83 | 66.2 % |
| A3 control (live) | `35c3eeadf58b` | 58.72 | 61.01 | 86.02 | 118.02 | 217/242/258 | 1.23 | 1.83 | 67.9 % |

Baseline mean (A1/A2/A3) 59.96 / 60.44 / 86.30 / 119.52; the K arms vs it: **K=2 −0.0/−3.4/−6.6/−8.7 %,
K=3 −4.2/−6.9/−8.9/−17.1 %, K=4 −4.1/−7.7/−11.4/−27.6 %, K=5 −5.1/−7.8/−23.7/−24.4 %** at C1/C2/C4/m4.
TTFT is unchanged (all within the ±10 ms boot noise; A3's 217 ms 64-token point is its first-rep cold
sample). A1↔A2↔A3 spread is 2–6 % on m2 — the multi-stream arms are the noisy ones; the K deficits exceed
it except K=2 at C1.

## Why

The adaptive policy already sits at the optimum of its own cost model: **1.23–1.26 drafts/round**, 67 %
of them kept, **1.83 tokens/round** for a ~30 ms round — 60 tok/s at C1, 11 % above the vLLM kit's 53.9.
The marginal draft is cheap (≈3.5 ms) but at 67 % survival each extra draft is worth less than it costs:
the expected tokens of a 5-deep round (≈3.1) arrive in a ~52 ms round (≈59 tok/s), i.e. no better than the
1.8-token 30 ms round. That is the same arithmetic `chooseK` performs, so the policy is already at its
maximum.

`TF_DS_FIX_K` is not a clean depth knob: it feeds `probabilities` 1.0, and the round loop uses those to
size the windows/allocation. At K=4/5 the verified drafts/round *fall* to 0.75–0.79 (below the adaptive
1.23) and tokens/round to 1.36 — the forced chances make the allocator reserve rows it then does not
convert. The arms therefore measure the switch's policy as a whole, not a pure depth sweep; every setting
is at or below the adaptive baseline, which is what matters for adoption.

The plan's "smaller gate (4/8)" does not exist to lower: prompt/decode row-invariant kernels already run
at ≤16 rows (`tri.decode_rows`), and single-stream rounds are 2.2 rows (1 + 1.2). `TF_DS_ROUND_ROWS` is
fixed at 16 by `start.sh` (the kit has no wider row kernels).

## Gates (restored image `35c3eeadf58b`, A3)

`validate` **8/8, concurrent == solo**; `toolcheck` OK; `needle` 125,573 tokens **CORRECT** (47.81 s,
2,626.7 tok/s); KV **1901 MiB display / 0 host**, pool 2236416, arena 3053, `the ranks agreed`;
MemAvailable 10.3/10.6 GiB after load; 0 memguard/stall/pair-broken/OOM/swap lines on either rank.
A2 (branch image) gates: validate 8/8, toolcheck OK, needle 125,557 CORRECT.

## Verdict

**Reject the single-stream draft-depth lever.** Forced depths 2–5 are flat (C1, K=2) to −28 % (C4, K=4);
nothing beats the adaptive policy; TTFT and quality are unaffected. Decode is already at the speculative
optimum for this drafter and round cost. No `.env` line, no switch, no patch; the A/B was env-only.

## Reproduction

```bash
env -u TF_DS_FIX_K IMAGE=tensorfold-dsv41:exl3-tp2-35c3eeadf58b ./start.sh restart   # baseline / restore
env TF_DS_FIX_K=3 IMAGE=tensorfold-dsv41:exl3-tp2-ff98665cab9b ./start.sh restart   # an arm
bash runs/perf/next-levers/phase-3/run_arm.sh <arm> <salt> [gates]
```
