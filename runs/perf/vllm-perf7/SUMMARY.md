# vLLM-perf7 port branches — combined test report (2026-12-04/05)

Head `administrator@192.168.88.56` (spark-6b20), repo
`/home/administrator/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks`.
Plan read: `perf/vllm-perf7-plan:docs/perf/vllm-perf7-port-plan.md` + each branch's doc.
Order run: branch 2 → branch 1 → branch 3, one branch per boot sequence, `develop` restored
between branches, no merge/rebase/push.

**Baseline (before any test):** `develop b5fc65f`, live image `5f093eacf193`,
`.env` sha256 `03ba0caf…`, `scripts/local.sh` sha256 `2da6768c…`, head clock 2190 MHz,
CONTEXT 1048576 · POOL 2236416 · PARALLEL 4 · MAX_TOKENS 65536 · SPILL_GIB 64 ·
TF_DS_PROMPT_WINDOW_ROWS 128 · TF_FILL_1/1/8192 · NCCL bundle.

---

## Branch 2 — `perf/moe-partial-bf16` · **REJECT**

| | |
|---|---|
| SHA | `acfd9ea70da9af6eb1f1bbe71d1014e2e96a5b11` |
| Image | `tensorfold-dsv41:exl3-tp2-74a11d7fe37e` (built `PREPARE=1 ./start.sh restart`, ~13 min incl. worker copy) |
| Switch | `TF_DS_MOE_PARTIAL_BF16=1` (unset = OFF), confirmed on both ranks |
| Boots | OFF#1 `moe-bf16-off1-1796418476` · ON `moe-bf16-on-1796419488` · OFF#2 `moe-bf16-off2-…` |
| Clocks | head 2190 MHz, worker 2184→2177 MHz during the round |

Cold prefill, tok/s median of 3 (cached=0 on every rep):

| Run | 8K | 32K | 64K | 128K |
|---|---|---|---|---|
| OFF#1 | 2248.2 | 2420.0 | 2444.7 | 2274.6 |
| ON | 2258.2 | 2441.1 | 2458.8 | 2281.3 |
| OFF#2 | 2250.6 | 2430.0 | 2448.9 | 2274.3 |
| **ON vs mean OFF** | **+0.4 %** | **+0.7 %** | **+0.5 %** | **+0.3 %** |
| OFF#1↔OFF#2 spread | +0.1 % | +0.4 % | +0.2 % | 0.0 % |

Per rep: OFF#1 8K 2218/2248/2254, 32K 2420/2326/2435, 64K 2445/2451/2438, 128K 2277/2275/2227;
ON 8K 2236/2261/2258, 32K 2412/2441/2442, 64K 2459/2459/2457, 128K 2284/2277/2281;
OFF#2 8K 2229/2251/2252, 32K 2415/2435/2430, 64K 2452/2449/2441, 128K 2275/2274/2274.

Decode / multi, tok/s (5 reps):

| Run | decode | C1 | C2 agg | C4 agg |
|---|---|---|---|---|
| OFF#1 | 60.17 | 60.51 | 89.85 | 123.06 |
| ON | 61.35 | 61.58 | 88.23 | 124.48 |
| OFF#2 | 61.00 | 62.95 | 89.83 | 122.50 |

Short TTFT 64/100/128 tok (10 reps): OFF#1 193/235/280 ms, ON 188/231/279 ms,
OFF#2 244(one-rep outlier)/234/280 ms — unchanged.

`exact` vs `--like` OFF: **16 of 44 cases differ** (expected: not bit-exact). Differences are
greedy token divergences on seed-dependent cases (`len_8000`/`len_64000` swap each other's
sha, `longconv_A2`, `longresume_1/2`, `repeat_2048`, `resume_2/3`, `solo_8`); the other 28
identical. Quality gates ON: `validate` 8/8 all passed, `toolcheck` OK, `needle` 194,871 tok
**CORRECT** (86.7 s prefill).

Boot/memory: ON arena **3060 MiB** (OFF 2940), `PROMPT_ALIAS` regions 1800 MiB, KV 1901/0,
pool 2236416, spill agreed; head MemAvailable 8.7–9.5 GiB, worker ~10–11 GiB after load.
Zero memguard/stall/pair-broken/DISABLED/NCCL-timeout/OOM on either rank in all three boots.

**Verdict: reject.** The gain is +0.3–0.7 % — at or inside the OFF↔OFF spread (0–0.4 %), far
below the predicted +2–5 %; decode/TTFT non-inferior, quality clean. The switch is worth
keeping as a record only. Evidence: `runs/perf/moe-partial-bf16/`.

---

## Branch 1 — `perf/mhc-prefill-fusion-stage2b` · **correctness harness: PASS (split) / mega not bitwise**

| | |
|---|---|
| SHA | `2da9ce1b55668891acb75d41ac4143b211bdf196` |
| Stage-2a image | `tensorfold-dsv41:exl3-tp2-d8e92155558a` (33.0 s loaded; serve unchanged: arena 2940, hcPrePf) |
| Cubin | `mhc_prefill.cubin` sha256 `fb64e00f…b9846e99`, 236,384 B, ELF sm_121 — matches |
| Kernels | `mhc_prefill_mega`, `li_mega`, `post_li`, `coef` all loaded/resolved from our cubin |
| Reference | vLLM kit `98341aa` `docker/patch/mhc_det.py`+`.cu` (NVRTC), the bitwise `mhc_post` + `mhc_prenorm` composition |
| Harness | serve stopped for the GPU run (rank owns the GPU), restarted after |

**packFn byte check** on real `layers.0.hc_attn_fn` / `hc_ffn_fn` `[24, 20480] f32`
(pack snapshot `45ee5d0f`), Zig `packFn` (verbatim from `mhc_prefill.zig`, Zig 0.17.0)
vs `mhc_det.pack_fn`:

```
attn  len=1228800  sha256 4753086b3c405629b3965d6b032e59bcc8c80794b941af1f8209487bd476dbe8  IDENTICAL
ffn   len=1228800  sha256 bd3251c429385dd9a182bf059ee102e98a293613751b590090172545ecdfcc26  IDENTICAL
```

**Kernel bitwise check** vs the reference at T = 25, 32, 64, 128, 512, 1024, 8192
(reference GEMM/norm chunked at its 32-row launch cap; rows independent):

| Output | post_li | coef | mega | li_mega |
|---|---|---|---|---|
| residual | **bitwise (all T)** | — | **bitwise (all T)** | — |
| layer_input | **bitwise (all T)** | — | not bitwise: 2/128k … 636/8192·5120 bf16 ulps, rms_rel ≤ 2.2e-5 | 4/128k … 514, rms_rel ≤ 2.4e-5 |
| post_mix | — | **bitwise (all T)** | differs: rms_rel ≈ 2.0–2.5e-6, max_abs ≤ 5.7e-6 | rms_rel ≈ 2.1e-6 |
| comb_mix | — | **bitwise (all T)** | differs: rms_rel ≈ 2.6–3.2e-6 | rms_rel ≈ 2.9–3.0e-6 |
| next_pre | — | **bitwise (all T)** | differs: rms_rel ≈ 1.9–2.2e-6 | rms_rel ≈ 2.0–2.5e-6 |

So the **split path (`post_li` + `coef`) is bitwise exact at every tested T**, while the
one-pass `mega`/`li_mega` kernels are not: residual stays bitwise, but the sinkhorn
coefficients differ at fp32 rounding (~2–3e-6 rms_rel) and `layer_input` differs in a handful
of bf16 ulps (worst rms_rel 5.3e-5). This matches the upstream kit's own gate, which accepts
`mega` at p/c/li ≤ 2e-3 and only calls residual bit-exact — the branch doc's
"every output bit must match" cannot hold for `mega` as shipped.

**`zig build test`** (engine `fbbc971` + all 66 branch patches, image `d8e92155558a`,
Zig 0.17.0, no GPU): **637/641 tests pass, 4 environment failures** — spill store,
spill `fsio` partial-write, `lanes.test.TF_DS_KV_SHARD` (Engram/RDMA fixture), and
`rank_wire` ABRT (InjectedFailure/RDMA). No `mhc_prefill` test fails. The branch's known
`decodeLaunches` 9-vs-10 test-only compile error appeared and was fixed with branch 2's
one-line `, null` hunk before the final run (test only).

**Verdict: correctness passed for the integration path; stage-2b can proceed using
`post_li` + `coef`, not the one-pass `mega`.** If the fused single pass is wanted, its
coefficient/layer_input drift must be accepted explicitly (upstream tolerance) or fixed to
bitwise. No serve A/B was run, as instructed. Evidence:
`runs/perf/mhc-prefill-fusion-stage2b/` (`mhc-check.json`+`.log`, `packfn-compare.txt`,
`zig-build-test*.log`, cubin, `build.log`).

---

## Branch 3 — `perf/moe-prefill-fp8` · **host compile PASS; GPU numeric/timing BLOCKED (port needed)**

| | |
|---|---|
| SHA | `d4d351d816975116a9e029506c9ab42fc362fe32` |
| Host compile image | `tensorfold-dsv41:exl3-tp2-5f093eacf193` |
| Serve | never booted with this branch (scaffold); engine still bf16 `exl3_experts.prompt` |

Host compile: **exit 0**, 13 kernels, **0 spill stores / 0 spill loads**, `sm_121a`.
Registers 118 (2 kernels), 120 (2), 125 (2), **128 (6)**, worklist 46 (+384 B smem).
Deviation: six kernels sit at 128, one above the doc's 118–127 band.

Two shipped-assumption breaks found before any number could be taken:
1. `scripts/build-moe-prefill-fp8.sh` points `EXL3_EXT` at
   `/…/exllamav3/exllamav3_ext`, which **does not exist in this image** — the image has no
   ExLlamaV3 at all (`vllm_exl3`, `exllamav3_ext`, `exllamav3` all MISSING). The compile above
   was re-run with the ExLlamaV3 headers from the vLLM kit's own
   `docker/cooperative/upstream/exllamav3.tar.gz` (read-only mount).
2. The kernel is **EXL3 MCG-only** (`kCbMcg = 1`), and `moe_prefill_tc.py`'s `unsupported()`
   requires codebook flags `(True, False, True, False, True, False)`. Our served EAQ v1 pack
   (`45ee5d0f`, `avg_bits 2.9`) stores **`mul1`** tensors (`w1.mul1`, no `.mcg`), so the tc
   arm cannot consume our real layer slices without a kernel/codebook change.
   `bench_prefill_tc.py` also imports `vllm_exl3.exl3 as P` for weight construction and
   `exllamav3_ext` for the fp32 reference arm; neither is in this image.

Consequently `tc` and `ref` arms were not run: no numeric check, no ms, **no FP8/fp16 ratio**,
and no absolute `max_rel`/`rms_rel` gate result is claimed.

**Verdict: blocked / port needed.** Host compile is clean, but the port must (a) support the
`mul1` codebook or reuse `exl3_experts.prompt`'s own decode, (b) reuse the engine's
`group_count`/`group_place`/`work_list` instead of vLLM's pointer tables, and (c) supply a
reference from our own pack (ExLlamaV3 is absent). Evidence: `runs/perf/moe-prefill-fp8/`
(`ptxas.log`, `sass_stats.txt`, `HOST-COMPILE.md`; the `.o`/SASS dump stays local).

---

## Live-serve restore (final)

`git switch develop` @ `b5fc65f`, `PREPARE=0 ./start.sh restart`, image
`tensorfold-dsv41:exl3-tp2-5f093eacf193`, 29.2 s loaded.
- `/health` ok, `warming:false`, pair not stalled/broken; both containers `Up`, same image.
- `the ranks agreed`, rank 0 and rank 1 **KV 1901 MiB display / 0 host**, pool 2236416,
  arena 2940 MiB, `PROMPT_ALIAS` 25 buffers 4253 MiB in 1800 MiB.
- `toolcheck` OK; temp-0 smoke `DEPLOYMENT OK`.
- `.env` sha256 `03ba0caf…` and `scripts/local.sh` sha256 `2da6768c…` unchanged; no
  `TF_DS_MOE_PARTIAL_BF16` in either rank; **no test branch left checked out**.
- Disk: head 2.6 TB free, worker 255 GB free; spill namespaces all ~20 K (old ones pruned),
  nothing deleted.
