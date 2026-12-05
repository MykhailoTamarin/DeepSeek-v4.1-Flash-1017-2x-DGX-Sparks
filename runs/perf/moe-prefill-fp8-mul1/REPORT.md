# perf/moe-prefill-fp8-mul1 — FP8 E4M3 routed-MoE prefill (mul1 / EAQ v1)

**Verdict: ADOPTED — on by default in `0075-moe-prefill-fp8.patch`.** The FP8 prefill is +19.5…+22.0 %
at 8K/32K/64K/128K with decode/TTFT flat and the KV reserve unchanged, and the quality gates pass. It is
non-bit-exact (`exact` 19/44 differ), so the gate is `validate`/`toolcheck`/`needle`, not identity.

## State

| | |
|---|---|
| Branch | `perf/moe-prefill-fp8-mul1` → merged to `develop` (base `4aee5eb`) |
| Patch | `zig/patches/0075-moe-prefill-fp8.patch` (renumbered from the branch's `0076`; the old candidate-mask-bits `0075` is **withdrawn**) |
| Image | `tensorfold-dsv41:exl3-tp2-35c3eeadf58b` (64 engine patches + this one + 2 inputs) |
| Switch | **default on**; `TF_DS_MOE_PREFILL_FP8=0` disables. `.env` pins `1` with comments; `.env.example` documents it |
| Config | `CONTEXT 1048576 · POOL 2236416 · PARALLEL 4 · MAX_TOKENS 65536 · SPILL_GIB 64`; `.env` `7afb273d…` (FP8 line added), `local.sh` `2da6768c…` |
| Host compile | 21 kernels, **0 spills**, **126–128 registers**, `sm_121a` |
| Live | image `35c3eeadf58b`, FP8 on with no per-boot env (self-check ran at first prompt) |

The mask-bits patch is withdrawn: the u8 pool mask is back, the prompt pass is 4,702 MiB of buffers in
1,913 MiB of shared regions, arena 3,053 MiB (the mask patch had made it 2,940). Its measurement is kept in
`LOCAL.md` §3.24.

## Numeric (real layers, integrated path)

The reference torch harness (`bench_prefill_tc.py`) needs `vllm_exl3`/`exllamav3_ext` and an MCG pack; this
image has no torch/exllamav3 and our pack is `mul1`, so the numeric gate is the engine's own first-call
self-check against the bf16 `exl3_experts.prompt` on the real weights (`TF_DS_MOE_PREFILL_FP8_VERIFY`, default 2),
plus a profile boot that compared every prompt-MoE call.

```
dsv41: moe prefill fp8 self-check ok: max_rel=1.407e-3 rms_rel=3.252e-2 cos=0.999472 (rows=2048, K=3/3)
dsv41: moe prefill fp8 self-check ok: max_rel=1.666e-3 rms_rel=3.038e-2 cos=0.999589 (rows=2048, K=3/3)
```

Per-call profile (wall clock around each path with a stream sync; 40 layers per pass; the served engine
chunks prompts at ≤2,048 rows): rows 128 **1.267×**, 509 2.120× (launch-bound), 1718 **1.660×**, 1900
**1.655×**, 1980 **1.674×**, 2048 **1.715×**. Errors at m=128…2048: max_rel 2.1–3.6e-3, rms_rel
2.2–3.4e-2, cos ≥0.9995, 0 non-finite. (`profile-ac71470c9512.log`; the FP8 code is the same as the final
image — only the mask patch and the default changed.)

The task's band (`max_rel ≤ 2e-2`, `rms_rel ≤ 5e-3`) is the **bf16** band; E4M3 per-row scaled quantization
lands at **2.2–3.4e-2 rms** (max_rel inside 2e-2). The reference's FP8 gate is `cos ≥ 0.996`, `rms ≤ 0.08`
(`moe_prefill_tc.py`), which this passes with margin.

Our pack's routed K pairs are 2/2 and 3/3 (no 2/3 or 3/4); the shared expert is 4/4, 4/5 or 5/5 and is launched
as its own work-list group. K = 2..5 are instantiated.

## A/B (image `54125ad56927`, same code except the default; OFF sets `=0`)

Cold prompts, unique salt, 3 reps, 2,190/2,177–2,184 MHz:

| | 8K | 32K | 64K | 128K |
|---|---|---|---|---|
| OFF (bf16) | 2,227.0 | 2,400.1 | 2,428.0 | 2,257.8 |
| ON (FP8) | **2,694.4** | **2,928.7** | **2,954.4** | **2,698.1** |
| **gain** | **+21.0 %** | **+22.0 %** | **+21.7 %** | **+19.5 %** |

Decode 62.1 vs 61.1 tok/s; multi 1/2/4 60.0/86.7/124.2 vs 60.9/89.6/123.7 tok/s; short TTFT
190/240/260 vs 200/240/280 ms.

### Memory and KV (same boots)

| | OFF | ON |
|---|---|---|
| KV display / host | **1,901 MiB / 0** | **1,901 MiB / 0** |
| Pool | 2,236,416 | 2,236,416 |
| Arena | 3,053 MiB | 3,053 MiB |
| Pass scratch | 4,702 MiB in 1,913 | 4,702 MiB in 1,913 |
| MemAvailable after load | 9.8 / 10.0 GiB | 9.7 / 11.0 GiB |
| MemAvailable after benches | 9.4 / 10.0 GiB | 9.3 / 10.0 GiB |

The FP8 scratch (a2 66 MiB, x_rot 21 MiB, token/weight/item buffers, plus a temporary 168 MiB reference
freed after the self-check) costs ≈0.1 GiB of MemAvailable in steady state. **The KV reserve is unchanged.**

## Default-on decision

**Yes.** +19.5–22.0 % prefill, decode/TTFT flat, KV and pool identical, arena identical, memory cost ≈0.1 GiB,
and `validate` 8/8 / `toolcheck` OK / `needle` CORRECT. The cost is numerical: per-layer MoE rms_rel ≈3e-2 and
`exact` 19/44 differ (some lengths change; recorded). The first-call self-check disarms to bf16 on any error,
and `TF_DS_MOE_PREFILL_FP8=0` is the explicit opt-out.

## Quality

| Gate | Result |
|---|---|
| `validate.py` | all passed (text, thinking, tool call/result, image, 21,875-tok prompt, 8/8 concurrent == solo) |
| `toolcheck.py` | OK |
| `needle.py` | 194,871 tok, prefill **74.6 s**, CORRECT |
| `exact.py` OFF→ON (`--like`) | **19 of 44 differ** (measured on `ac71470c9512`; the mask patch was bit-identical, so the final image keeps the same differences) |

## Deviations

1. Numeric/timing on the integrated engine path, not the reference torch harness (no torch/exllamav3 in the
   image; the harness is vLLM/MCG-only).
2. No single m=4096/8192 MoE call exists (the engine chunks at ≤2,048 rows); the end-to-end 8K–128K A/B is the
   large-m evidence.
3. `rms_rel ≤ 5e-3` is a bf16 band; FP8 is 2.2–3.4e-2 rms (reference gate 0.08).
4. A/B measured on `54125ad56927`, the same code as the final `35c3eeadf58b` except the default; the final
   image was confirmed default-on with no env (self-check engaged) and 8K/64K 2,530/2,936 tok/s (1 rep, cold).
5. The candidate-mask-bits patch was removed on request after the A/B; the u8 mask is back (arena +113 MiB).
   Mask removal is bit-identical, so the OFF baseline moved only by boot noise (−0.2…−0.9 % vs the old OFF).

## Evidence

`runs/perf/moe-prefill-fp8-mul1/`: `REPORT.md`, `COMMANDS.md`, `RUN-CONFIG.txt`, `prefill-off-v2.json`,
`prefill-on-v2.json`, `decode-off-v2.json`, `decode-on-v2.json`, `ttft-off-v2.json`, `ttft-on-v2.json`,
`exact-off.json`, `exact-on.json`, `profile-ac71470c9512.log`, `prefill-default-on-quick.json`,
`image-build-final.log`, `ptxas.log`, `sass_stats.txt`, `nvcc.version.txt`, `salt-off-v2.txt`,
`salt-on-v2.txt`. `host_compile.o`/`host_compile.sass` stay untracked (13 MB).
