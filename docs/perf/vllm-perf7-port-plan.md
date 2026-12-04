# vLLM perf7 → TensorFold port plan (2026-12-04)

Source: `sfxnz/DeepSeek-V4.1-Flash-1017-EXL3-2.7bpw-vLLM-2x-DGX-Spark` @ `98341aa`
(`e22-perf7`). Our kit: `develop` @ `b5fc65f`, live image `5f093eacf193`.

This plan covers the three levers worth testing from that repo. It is deliberately
split so each lever gets its own boot sequence and attribution.

## What transfers and what does not

| Their lever | Our equivalent | Verdict |
|---|---|---|
| CED decoder replay (2670 rows) | `replayCut` at layer 20, cuts to 128 rows (upstream) | already have |
| Tensor-core EXL3 MoE prefill (perf2 TC) | `experts.cu` `mma` path, trellis decoded once per 64-row member chunk | already have, bf16 |
| FP8 E4M3 MoE prefill (perf6) | none; bf16 `m16n8k16` | **port: branch 3** |
| BF16 MoE output (perf5) | `pm`/`gm` fp32 all-gather | **port: branch 2** |
| MXFP8 cuDNN dense/wo_a (perf7) | EXL3 dense → fp16 Triton `_gemm`; no MXFP8 weights | not a drop-in |
| Fused MLA→FP8 (perf7) | bf16 attention output → EXL3 wo_a | needs a pack change |
| mHC prefill fusion (perf5) | `0078` stage-2a scaffold exists | **port: branch 1** |
| Scheduler prefill sharing (perf2) | `TF_FILL_*` + `PREFILL_INTERLEAVE_MS=250` | equivalent, adopted |
| Prefix retention 4096 | 2048-token grid + 512 MiB memory tier + 64 GiB spill | already better |
| KV/UMA freeing (headless, vision, WKV collapse, zygote, packed groups) | display KV 1901/1920 MiB, 2.24M pool, 9.1 GiB free | not our constraint |
| DSpark split-K/chained drafts/MXFP4 GEMV | native drafter; decode already faster | not needed |
| `NCCL_PROTO=^LL128` | allowlist blocks `^`; `Simple` neutral | blocked, small |
| `max_tokens=1` draft skip | already skips the round when `st.out >= budget` | already have |

The headline prefill gap is the FP8 stack. Their 64K cold prefill is 4,499 tok/s
vs our 2,424; FP8 vs FP16 tensor cores is ~2× and their 2.7 bpw pack is ~7 %
smaller than our 2.9 bpw. Decode and KV are not gaps: their C1 53.9 tok/s is
below our 59.6 (12-02 decode cell) / 80.7 (README sparkDash prose cell), and
their 3.04M KV tokens are a 500K-window pool, not our 1M-window/2.24M-position
display-reserve pool.

## Branches

| Branch | Lever | Status | Base | Expected |
|---|---|---|---|---|
| `perf/mhc-prefill-fusion-stage2b` | fused mHC prefill | **correctness harness only** (not serve-wired) | `develop` | bitwise pass first; perf later |
| `perf/moe-partial-bf16` | bf16 MoE partial exchange | **runnable serve A/B** | `develop` | +2–5 % prefill |
| `perf/moe-prefill-fp8` | FP8 E4M3 MoE prefill | **kernel scaffold** (not serve-wired) | `develop` | reference kernel numeric check; port later |

A combined `perf/vllm-perf7-bundle` is possible but not created: it would confound
the prefill attribution. Test one branch per boot sequence.

## Branch 1 — `perf/mhc-prefill-fusion-stage2b`

**What is there.** `0078-mhc-prefill-stage2.patch` (stage 2a) adds
`mhc_prefill.zig`: loads the reference cubin and resolves `mhc_prefill_mega`,
`mhc_prefill_li_mega`, `mhc_prefill_post_li`, `mhc_prefill_coef`; packs
`fn_w [24, K] f32` into the stage-major RNE-TF32 `fnp` layout. Stage 2b adds
the bitwise harness and the `TF_DS_MHC_PREFILL_FUSED` switch plumbing. The
serve path is **not** replaced on this branch.

**Why it is worth testing.** The reference kernel fuses the post + layer-input
RMSNorm + TF32 prenorm GEMM + Sinkhorn; the vLLM perf5 bundle measured
+4.9/+6.2/+8.4 % at 4K/16K/64K, but that bundle also included the BF16 MoE
output and the short-prompt graph, so the mHC part alone is unmeasured.

**Files.** `zig/mhc_prefill.cu` (reference source, already staged),
`scripts/build-mhc-prefill.sh` (cubin build), `zig/patches/0078-...patch`,
`docs/perf/mhc-prefill-fusion-stage2b.md`.

**Gate before any perf test.**
1. Build the cubin with `scripts/build-mhc-prefill.sh` on the head.
2. Load it and resolve all four kernels.
3. Compare `packFn` byte-for-byte with the reference `mhc_det.pack_fn` on a
   real `hc_attn[0]`/`hc_ffn[0]` `fn_w [24, 20480] f32`.
4. Run the fused `mega`/`li_mega` and the current `hcPrePf`/`_hc_finish` on
   the same inputs at T = 25, 32, 64, 128, 512, 1024, 8192; compare every
   output bit. Any differing bit = reject/disarm; never accept a tolerance.
5. Only then wire the switch and A/B with the switch ON vs OFF on the same
   image: prefill 8K/32K/64K/128K, decode/multi 1/2/4, short TTFT 64/100/128,
   `exact` 44/44, `validate`, `toolcheck`, `needle`.

**Do not** run a prefill A/B on this branch until step 4 passes. The branch
is a correctness harness, not a perf result.

## Branch 2 — `perf/moe-partial-bf16`

**What it does.** The MoE partial `ch.pm` is fp32 `[cap, D]`; the two ranks
all-gather it as fp32 `[world, n, D]` (~84 MB per layer per 8K chunk sent per
rank). The branch adds `TF_DS_MOE_PARTIAL_BF16=1` (default off):
- cast `pm` fp32 → `pm_b` bf16 (`f32ToBf16` kernel);
- all-gather `pm_b` as `ncclBfloat16` into `gm_b`;
- cast `gm_b` bf16 → `gm` fp32 (`ops.toF32`, exact) so `hcPost` is unchanged.

This halves the MoE partial network traffic. It is **not bit-exact**: the
partials are rounded to bf16 before the cross-rank sum. The gate is quality
(`validate`, `toolcheck`, `needle`, `exact` differences recorded) and
non-inferiority of decode/TTFT/memory, not `exact` identity.

**Files.** `zig/patches/0079-moe-partial-bf16.patch`,
`zig/kernels/cuda/dsv41_ops.cu` (the `f32_to_bf16` kernel),
`zig/src/families/dsv41/ops.zig`, `zig/src/families/dsv41/prompt.zig`,
`zig/patches/README.md`, `docs/perf/moe-partial-bf16.md`.

**Test.** Same image, switch OFF vs ON, same salt, spill 64, NCCL bundle:
- cold prefill 8K/32K/64K/128K, 3 reps, `cached=0`;
- decode/multi 1/2/4 streams, 5 reps;
- short TTFT 64/100/128, 10 reps;
- `exact` 44/44 (record differences; do not expect identity);
- `validate`, `toolcheck`, `needle`;
- both ranks: memguard/stall/pair-broken/OOM/swap; `free -h` minima;
- boot log: arena and `PROMPT_ALIAS` regions (the two bf16 buffers add ~126 MB
  to the arena; the `PROMPT_ALIAS` regions should stay 1800 MiB).

Expected: +2–5 % prefill if the gather is a material share; decode/TTFT flat.
If the prefill gain is within the pair's boot noise, reject.

## Branch 3 — `perf/moe-prefill-fp8`

**What it does.** Stages the reference `moe_prefill_tc.{cuh,cu}` (1311 + 380
lines, MIT, from the vLLM kit) under `zig/kernels/cuda/reference/`, with a
port note mapping its work list / trellis decode / FP8 E4M3 scales to our
`exl3_experts.prompt` (`experts.cu` v19: work list, `mma` kernel, `down`
kernel, `down_combine`). It is a **kernel scaffold**, not a serve change: the
engine still runs the bf16 path.

**Why it is the big one.** perf6 measured 1.23–1.30× per layer and +9.5/+6.7/
+8.6 % at 4K/16K/64K. Our MoE prefill already decodes each trellis tile once
per 64-row member chunk; the FP8 variant is the same scheduling with E4M3
weights/inputs, per-row Cauchy-Schwarz scales, and `m16n8k32` MMA.

**Test.** On the head, in the serving image:
1. Compile the reference kernel standalone against the image's ExLlamaV3
   headers (`kernel_study/moe_prefill/host_compile.sh` equivalent).
2. Run its synthetic self-check (K pairs 2/2, 2/3, 3/3, 3/4; uniform and
   census routings; edge cases) and report max_rel/rms_rel vs the fp32
   reference.
3. Run one real layer's prefill rows (m=4096 and 8192) through the reference
   kernel and the current `exl3_experts.prompt`; compare with the kit's
   tolerance (`max_rel <= 2e-2`, `rms_rel <= 5e-3`) and time both.
4. Only if the numeric and timing checks pass, write the engine patch
   (`TF_DS_MOE_PREFILL_FP8`, default off), self-check at boot, and A/B.

**Do not** boot the serve with an FP8 path before step 3 passes. The reference
kernel is vLLM/ExLlamaV3-shaped; our weight layout and work list must be
matched first.

## Common test protocol (DGX Spark agent)

Head: `administrator@192.168.88.56`, repo
`/home/administrator/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks`. Worker is reached
by `./start.sh` over its own link.

1. `git fetch origin <branch>`; `git switch <branch>`; read
   `docs/perf/<branch>.md` and this plan.
2. Record `git rev-parse HEAD`, `git status -sb`, `.env` sha256,
   `scripts/local.sh` sha256, GPU clocks, `CONTEXT`, `POOL`, `PARALLEL`,
   `MAX_TOKENS`, `SPILL_GIB`, and the salt.
3. Build only if the branch changes `zig/` or the CUDA/Triton sources:
   `PREPARE=1 ./start.sh restart` detached, log under `runs/perf/<branch>/`.
4. One branch per boot sequence. Do not stack branches. Do not change `.env`
   permanently: export per boot and restore. `TF_DS_*` goes to both ranks.
5. Use `setsid nohup ./start.sh restart > /tmp/opencode/<branch>.log 2>&1 < /dev/null &`.
6. After boot: `/health`, both containers, both ranks' logs for
   `memguard`, `stall`, `pair-broken`, `DISABLED`, NCCL timeout, OOM/swap.
7. Evidence under `runs/perf/<branch>/` (JSON, logs, summary). Never delete
   `runs/perf/`.
8. Report per AGENTS §5: image/kit/env, per-size tables, verdict, rollback.

**Safety.** The live serve is shared. Do not restart/stop/rebuild without the
user's go-ahead. Do not enable a lever by default. Do not merge to `develop`
from a test branch. `.env` is git-ignored; never commit it.

## Open questions

- Branch 2's arena cost: the two bf16 buffers add ~126 MB; verify the boot
  arena stays inside the display/`PROMPT_ALIAS` budget.
- Branch 1's arithmetic: the reference kernel is bitwise to vLLM's
  `mhc_det`, not yet proven bitwise to TensorFold's `hcPrePf`; the harness
  must prove it before integration.
- Branch 3's layout: the reference work list sorts rows by expert on the
  device; our `exl3_experts.prompt` already has `group_count`/`group_place`/
  `work_list`. The port should reuse those, not copy the vLLM list.
- Their 2.7 bpw pack is 7 % smaller than ours; part of the prefill gap is the
  pack, not the kernel. Do not attribute the whole gap to FP8.
