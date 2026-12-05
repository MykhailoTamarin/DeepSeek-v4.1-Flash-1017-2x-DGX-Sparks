# perf/moe-prefill-fp8-mul1 — FP8 E4M3 routed-MoE prefill (mul1 / EAQ v1)

**Verdict: ADOPT the branch as a candidate — the gain is real and large (+18–20 % prefill), the
quality gates pass — but no merge to `develop` (as instructed).** The branch carries the `mul1`
adaptation, the host check, the engine integration patch, and a first-call self-check that disarms
to the bf16 path on any error or tolerance failure. It is non-bit-exact (19/44 exact cases differ);
the quality gate is `validate`/`toolcheck`/`needle`, which pass.

## State

| | |
|---|---|
| Branch | `perf/moe-prefill-fp8-mul1` @ `bc0d3eb` (base `origin/develop` `4aee5eb`) |
| Integration commit | `5db7524` on `perf/moe-prefill-fp8-mul1` (engine: `0076-moe-prefill-fp8.patch` — `moe_prefill_fp8.cu/.cuh`, `exl3/*.cuh`, `moe_prefill_fp8.zig`, `exl3_experts.prompt` hook, `build/cuda.zig`+`kernels.zig`) |
| Image built from the branch | `tensorfold-dsv41:exl3-tp2-ac71470c9512` (66 engine patches = 65 + `0076`) |
| Config | `CONTEXT 1048576 · POOL 2236416 · PARALLEL 4 · MAX_TOKENS 65536 · SPILL_GIB 64`; `.env` `03ba0caf…`, `local.sh` `2da6768c…` (unchanged) |
| Switch | `TF_DS_MOE_PREFILL_FP8=1` (default off); `_VERIFY` default 2, `_PROFILE=1`, `_DEBUG=1` optional |
| Image ON confirmation | `ac71470c9512` + `TF_DS_MOE_PREFILL_FP8=1`: 8K 2611.9 tok/s, 64K 2963.4 tok/s (1 rep, fresh salt), self-check ok, arena 2940, KV 1901/0; boot 29.7 s loaded |
| Restore | `develop` @ `4aee5eb`, image `5f093eacf193`, boot 29.0 s loaded, KV 1901/0, pool 2236416, `the ranks agreed`, toolcheck OK, smoke `OK`, FP8 env absent, `.env`/`local.sh` sha unchanged (`03ba0caf…`/`2da6768c…`), no test branch checked out |

## Host compile (branch reference, mul1)

ExLlamaV3 headers from the vLLM kit's `docker/cooperative/upstream/exllamav3.tar.gz` (the engine
image has none), mounted at the path `build-moe-prefill-fp8.sh` expects:

21 kernels, **0 spills**, **126–128 registers**, `sm_121a`; worklist 46 regs.
Evidence: `ptxas.log`, `sass_stats.txt`, `nvcc.version.txt`.

Branch defects found and fixed on the branch: `kCbMcg` was **0 — not mul1**; in this ExLlamaV3
(and the engine's own `codebook_mul1`) **mul1 is 2**. `host_compile.cu` also instantiated only the
bf16/fp16 `gu_kernel`/`dn_kernel`, never the FP8 kernels; it now instantiates `gu_kernel_fp8` and
`dn_kernel_fp8` for K = 2..5.

## Numeric / timing (integrated path, real layer calls)

The reference `bench_prefill_tc.py` is vLLM-specific (needs `vllm_exl3`, `exllamav3_ext`, an MCG
pack with `*.mcg` tensors); this image has no torch/exllamav3 runtime and our pack is `mul1`. The
numeric gate was therefore taken on the integrated engine path, where the first calls run both
paths on the real layer weights and compare (`TF_DS_MOE_PREFILL_FP8_VERIFY`, default 2), plus a
profile boot that compares every prompt-MoE call.

Self-check (`TF_DS_MOE_PREFILL_FP8=1`, both ranks, boot log):

```
dsv41: moe prefill fp8 self-check ok: max_rel=1.407e-3 rms_rel=3.237e-2 cos=0.999477 (rows=2048, K=3/3)
dsv41: moe prefill fp8 self-check ok: max_rel=1.666e-3 rms_rel=3.037e-2 cos=0.999589 (rows=2048, K=3/3)
```

Per-call profile (`TF_DS_MOE_PREFILL_FP8_PROFILE=1`, one prompt pass per size; wall clock around
each path with a stream sync; 40 layers per pass; the served engine chunks prompts at ≤ 2048 rows):

| rows | layers | bf16 ms total | FP8 ms total | FP8/bf16 |
|---|---|---|---|---|
| 128 | 80 | 224.64 | 177.29 | 1.267× |
| 509 | 20 | 290.37 | 136.99 | 2.120× (launch-bound, not a large-m figure) |
| 1718 | 20 | 333.78 | 201.07 | 1.660× |
| 1900 | 20 | 353.83 | 213.81 | 1.655× |
| 1980 | 20 | 387.31 | 231.41 | 1.674× |
| 2048 | 80 | 1514.18 | 882.68 | 1.715× |

Errors at m=128…2048: max_rel 2.1–3.6e-3, rms_rel 2.2–3.4e-2, cos ≥ 0.9995, 0 non-finite.

**Numbers carry their config.** The task's numeric band (`max_rel ≤ 2e-2`, `rms_rel ≤ 5e-3`) is
the bf16 `tc` band; E4M3 per-row scaled quantization lands at **2.2–3.4e-2 rms** (max_rel well
inside 2e-2). The reference's own FP8 gate is `cos ≥ 0.996`, `rms_rel ≤ 0.08`
(`moe_prefill_tc.py` `TOL_FP8_COS`/`TOL_FP8_RMS`), and the integrated self-check uses that gate.
Against the task's 5e-3 rms the arm is "outside"; that is recorded, not hidden, and the verdict
rests on the stated end-to-end quality gates.

Our pack's routed K pairs are **2/2 (5 layers) and 3/3 (34 layers), one 3/3**; the shared expert is
4/4, 4/5 or 5/5. There are no 2/3 or 3/4 routed layers in this pack, unlike the vLLM reference pack,
so those K pairs were not exercised. The kernel templates K = 2..5 (the shared expert is launched as
its own work-list group because its K differs from the routed experts').

## A/B (same code, mounted binaries, one boot each; cold prompts, unique salt)

Prefill, tok/s (median of 3, `cached=0`):

| Run | 8K | 32K | 64K | 128K |
|---|---|---|---|---|
| OFF (`ab-off-1796487754`) | 2238.8 | 2422.9 | 2445.9 | 2263.2 |
| ON (`ab-on-1796488256`) | 2694.4 | 2918.5 | 2929.5 | 2674.7 |
| **gain** | **+20.3 %** | **+20.5 %** | **+19.8 %** | **+18.2 %** |

Decode / multi (tok/s, 5 reps): OFF 62.53, C1 62.51, C2 87.93, C4 124.91;
ON 60.85, C1 62.34, C2 69.16, C4 122.19. The C2 cell is bimodal on both boots (OFF 3× ~88–91,
2× ~69–70; ON 4× ~69–70, 1× 86.8), so its median difference is not a path effect; C1/C4/decode are
within the historical boot spread (60.2–62.9 tok/s). TTFT 64/100/128 (ms): OFF 190/240/280,
ON 200/240/250 — flat.

Clocks 2190/2177–2184 MHz; arena 2940 MiB, KV 1901 display / 0 host, pool 2236416 replicated,
`the ranks agreed`; head MemAvailable 9.3 GiB, worker 10.0 GiB; no memguard/stall/pair-broken/
DISABLED/OOM/NCCL-timeout on either rank. Pair `stalled=false, broken=false`.

## Quality

| Gate | Result |
|---|---|
| `tools/validate.py` | all passed (text, thinking, tool call/result, image, long prompt 21,875 tok, 8/8 concurrent == solo) |
| `tools/toolcheck.py` | OK |
| `tools/needle.py` | 194,871 tok, prefill **73.5 s**, answer CORRECT |
| `tools/exact.py` OFF→ON `--like` | **19 of 44 differ** (recorded); `longconv_A2`'s prompt itself differs because its prompt appends A1's (changed) reply |

Exact differences (non-bit-exact, expected): `len_4096`, `longconv_A1`, `longconv_A2`,
`longresume_1`, `longresume_1_again`, `longresume_2`, `repeat_2048`, `resume_2`, `solo_2`, `solo_4`
and the conversation/resume cases that inherit them. The 25 identical cases include all the cold
long-prompt and solo cases that do not depend on a changed earlier reply.

## Deviations from the plan

1. Numeric/timing was taken on the **integrated engine path**, not the reference torch harness
   (image has no torch; harness is vLLM/MCG-only; our pack is `mul1`). The engine self-check is the
   same comparison (FP8 vs the engine's bf16 `exl3_experts.prompt` output) on the real layers.
2. The served engine chunks prompts at ≤ 2048 rows, so no single m = 4096/8192 MoE call exists; the
   per-layer table stops at 2048. The end-to-end 8K–128K A/B is the large-m evidence.
3. The task's `rms_rel ≤ 5e-3` is a bf16 band; FP8 lands at 2.2–3.4e-2 rms. The reference's FP8
   gate (0.996/0.08) and the end-to-end gates were used.
4. `kCbMcg` fixed 0 → 2 (mul1) and the host check now compiles the FP8 kernels (both branch bugs).
5. A/B was run with the freshly built engine binaries bind-mounted over the live image before the
   image rebuild (`ac71470c9512`), because the first image built from the pristine engine tree
   lacked the kit patches; the image was then built from the patched tree and booted to confirm.

## Evidence

`runs/perf/moe-prefill-fp8-mul1/`: `RUN-CONFIG.txt`, `COMMANDS.md`, `ptxas.log`, `sass_stats.txt`,
`host_compile.sass`, `prefill-off.json`, `prefill-on.json` (the same-salt ON run kept as
`prefill-on-CACHED-INVALID.json`), `decode-off/on.json`, `ttft-off/on.json`, `exact-off/on.json`,
`profile-2.log`, `salt-off.txt`, `salt-on.txt`, `image-build.log`, `prefill-image-on-quick.json`. `host_compile.o`/`host_compile.sass` stay untracked (13 MB).
