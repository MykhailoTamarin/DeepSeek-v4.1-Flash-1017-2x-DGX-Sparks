# perf/moe-fp8-tuning — SUMMARY

**Verdict: REJECTED (flat).** The plan's shared-expert/K=2 hypothesis was implemented as `0077` (per-K gu pipeline
depth: K=5 3→2 stages so the 5/5 shared expert gets 2 CTAs/SM instead of 1; K=2 3→4 stages) and A/B'd on one image
(`e217f999447f`) with the switch per boot.

- **A/B, cold prefill tok/s (medians of 3, unique salt per boot), 8K/32K/64K/128K:**
  warm control (unset) **2,707 / 2,934 / 2,964 / 2,700**; `TF_DS_MOE_FP8_TUNE=1` **2,710 / 2,940 / 2,971 / 2,709**;
  `k5` **2,702 / 2,926 / 2,962 / 2,698**; `k2` **2,703 / 2,924 / 2,953 / 2,693**.
  **on +0.15/+0.22/+0.25/+0.32 %, k5 −0.2…−0.06 %, k2 −0.1…−0.4 % — all inside ±0.4 % (boot noise).**
  The first "off" boot was cold after the build (8K 2,604); it produced an apparent +4.1 % that the warm control
  removed.
- **Decode/TTFT:** unchanged path; within boot noise (C4 116.5–123.5 across boots; TTFT flat).
- **Gates (off/on full arms):** validate 8/8, toolcheck OK, needle 131K CORRECT, self-check `cos 0.99955/0.99967`,
  KV 1901 display/0 host, pool 2236416, arena 3053, `the ranks agreed`, 0 memguard/stall/pair/OOM/swap, `exact` 0
  errors (identity checks differ — FP8 is not bit-exact).
- **Why:** K=5 at 55,312 B smem was 1 CTA/SM on the 102,400 B/SM carveout; fixing it to 36,880 B (2 CTAs) changed
  nothing, so the gu kernel is bandwidth-bound (trellis weights), not occupancy/pipeline-bound.

Image `e217f999447f`; branch `perf/moe-fp8-tuning` @ `db6ed90`; evidence `runs/perf/moe-fp8-tuning/`; the live serve
was restored to `35c3eeadf58b` (loaded 29.6 s, toolcheck OK, smoke `DEPLOYMENT OK`, `.env`/`local.sh` unchanged).
