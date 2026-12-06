# Attention investigation — what the `attn` phase actually is (read-only, 2026-12-06)

Branch `perf/next-levers`. **No serve change, no boot, no image.** Sources read at the live refs:
engine `TF_REF=fbbc97132cd0`, kit `KIT_REF=abe07c7d509a`, image `35c3eeadf58b`; the phase numbers are the
existing `RANK1_PROFILE=2` evidence (`runs/perf/prefill-profile-2026-12-05/`), reused, not re-run.

## Verdict

**NO-GO for an attention/KV-decode branch.** The `attn` phase is **not** KV decode and **not** one kernel:

1. The KV is already **4.5 bits/element** (FP4 codes + scales; window ring bf16, 128 rows). An FP8-KV
   change would *increase* KV bytes 1.8×; the vLLM kit's FP8 KV is the larger format.
2. `attn` is a **bucket around the whole attention block** (`prompt.attention()`): five EXL3 dense
   projections, the sparse-attention core, and — on 8 of 40 layers — the sparse indexer. The
   all-gather is **not** in it (`gather_a` is a separate phase, 5.3 %).
3. By FLOPs the **dense EXL3 projections are the largest component at every size** (60.5 % of
   dense+sparse+index FLOPs at 8K, 35.4 % at 128K); at 128K the indexer is the largest single FLOP
   term (44.2 %) and the sparse core's KV traffic grows with the working set. Central estimate of the
   time split at 128K: **projections ≈ 50 %, sparse core (compute + KV traffic) ≈ 30–45 %, indexer
   ≈ 10–20 %**. At 8K: projections ≈ 60 %, sparse core ≈ 35 %, indexer ≈ 2 %.
4. A perfect sparse-core rewrite (2×, which the 255-register / 16-head working set makes unlikely)
   is worth **≈ 4.5–5 % overall** (8.6 % of prefill at 8K, 9.5–14 % at 128K, halved); the branch the
   profile ranking actually justifies is **FP8/MXFP8 on the five MLA projections** (≈ **15–16 %** of
   prefill by time, **+3.5–5 %** overall at 1.3–1.5×) plus the `mix_*` GEMMs (10.4 %) — the deferred
   FP8-dense lever, ~**26 %** of prefill in total, not the 10.4 % the plan assumed for `mix_*` alone.

A future attention branch should open with a **sub-phase timer** (the decode path already has
`a_in/a_q/a_idx/a_core/a_woa`; the prompt path does not), not with a kernel rewrite.

## What the `attn` bucket contains (code map)

`model.zig:661-676` marks the prompt phases: `engram → mix_attn → attn → gather_a → mix_ffn → moe →
gather_m`. Everything between the `mix_attn` and `attn` marks is `prompt.attention()`
(`zig/src/families/dsv41/prompt.zig:721-851`):

| Step | Code | Work per row (rank) | Phase |
|---|---|---|---|
| `wq_a` 5120→1280, `wkv` 5120→512 | `prompt.zig:739-744` | 9.18 MMAC, **replicated** | attn |
| `q_norm`, `wq_b` 1280→32·512 | `:745-747` | 20.97 MMAC, split by heads | attn |
| `ropeHeads(q)` | `:747` | 32×64 roped | attn |
| window ring gather + `kvNormRope` | `:748-770` | 128 keys/row | attn |
| `kvSourceUpdate` + `fp4Store` (compressed KV) | `:776, 857-912` | ratio 1/2 layers only | attn |
| `indexer()` — `_index_score_rows` + top-k | `:784, 926-996` | 8 calls, see below | attn |
| `sparseAttn` — `_sparse_attn_part` | `:796-815`, `tri_attn.zig:75-132` | 32 heads × 640 keys × 512 § QK+PV | attn |
| `ropeHeads(o)`, `wo_a` (4 groups), `wo_b` | `:816-850` | 4.72 MMAC | attn |
| `gather(pa)` all-gather | `:851` → `model.zig:669` | — | **gather_a (separate)** |

Sizes from `config.json`: 40 target layers, hidden 5120, 64 heads (32/rank), head_dim 512, q_lora 1280,
o_lora 1024/8 groups, `sliding_window=128`, `index_topk=512`, `index_n_heads=32`,
`index_head_dim=128`, `compress_ratios` = 2×ratio-0, 18×ratio-2, 20×ratio-1, `index_source_layer_ids`
= {2,8,14,20,24,28,32,36} → **the indexer runs on 8 of 40 layers**, five at ratio 1 and three at ratio 2.

Sparse-attention shape (`tri_attn.zig:76-97`): `HB=16` heads per CTA, `BN=32` keys, `NBLK = window/32 +
pow2(⌈512/32⌉) = 4+16 = 20` blocks = **640 keys per row at every position** (the 512 selected keys are
`-1`-padded, never shortened), `SPLITS=1` for prompt chunks. Grid = (rows, 2 groups); per rank 32 heads
= **2 CTAs per row per layer**.

Indexer shape (`tri_index.zig:67-94`): prompt chunks take `_index_score_rows`, 1 warp per CTA, tile
`BN=64` keys, grid = (rows, ⌈n_comp/64⌉) — at 128K that is 4,096 × 2,048 CTAs per index layer per chunk.

## FLOP budget (rank, per prompt row, from the plan's TP2 split — `plan.zig:1-6`)

| Component | MMAC/row | Where |
|---|---:|---|
| `wq_a` (replicated) | 6.55 | attn |
| `wkv` (replicated) | 2.62 | attn |
| `wq_b` (32 heads) | 20.97 | attn |
| `wo_a` (4 groups × 4096×128) | 2.10 | attn |
| `wo_b` (512←5120) | 2.62 | attn |
| **dense total ×40 layers** | **1,394.6** | attn |
| sparse core, 38 compressed × 2·32·640·512 | 797.0 | attn |
| sparse core, 2 window-only × 2·32·128·512 | 8.4 | attn |
| **sparse total** | **805.3** | attn |
| indexer at 8K (avg `n_comp`, 5×r1 + 3×r2) | 105 | attn |
| indexer at 128K | 1,745 | attn |

Shares of dense+sparse+index FLOPs: **8K 60.5 / 34.9 / 4.5 %**, 64K 45.9 / 26.5 / 27.5 %,
**128K 35.4 / 20.4 / 44.2 %**. The dense share is constant per row; the indexer's is O(context).

## What the existing profile says about time

`runs/perf/prefill-profile-2026-12-05/*-rank1.log` (per-chunk means × `chunks`, REPORT §2):

| prompt tokens | attn ms total | µs/attn-row | attn share | indexer-implied share* |
|---:|---:|---:|---:|---:|
| 7,873 | 861.7 | 109.4 | 24.6 % | ~1 % |
| 31,408 | 3,444.0 | 109.7 | 26.9 % | ~5 % |
| 62,768 | 7,222.6 | 115.1 | 28.3 % | ~11 % |
| 125,575 | 16,616.8 | 132.3 | 31.7 % | ~18 % |

\* linear fit of µs/row vs tokens over 8K→128K: constant **107.9 µs/row**, context term
**1.95e-4 µs/row per token** = 24.4 µs at 128K. The context term is the indexer (compute, O(n)) plus
the sparse core's KV working-set misses (L2 → HBM); everything before the first chunk's indexer is in
the constant. If the whole term were the indexer, it runs at ~137 TFLOPS (3.34 GFLOP/row at 128K); if
half of it is KV misses, the indexer is ~1.5× faster still. Either way the **indexer is ≤ 20 % of attn
at 128K and ~1–2 % at 8K**.

The constant part (107.9 µs/row) is dense projections + sparse-core compute + norms/ropes/KV stores.
Those two dominate and the aggregate cannot separate them; the FLOP split (63.4 : 36.6 dense : sparse)
is the best available estimate, i.e. **dense 68 µs, sparse 40 µs per row** if both run at the same
effective rate (~41 TFLOPS). A dense-at-100-TFLOPS / sparse-at-23-TFLOPS split also fits the same 108 µs,
so the honest range at 8K is dense 26–63 %, sparse 35–73 %; the top of that range is implausible (the
sparse kernel would be 3× slower per FLOP than the FP4 indexer), which is why the central estimate is
dense ≈ 60 %.

## Kernel evidence (kit `aot/cubins`, `TF_REF=fbbc971`)

`aot.json` variant `_sparse_attn_part` prompt shape (`H=32, HD=512, HB=16, WIN=128, BN=32, SPLITS=1,
NBLK=20, FINAL=1, PACKED=1`), 4 warps, **50,176 B dynamic smem** + 1,024 static:

- `cuobjdump -res-usage`: **REG 255**, stack 24. 255×128 = 32,640 registers → **2 CTAs/SM** exactly
  (65,536/32,640 = 2.0), 8 warps of 64 → **12.5 % warp occupancy**.
- `nvdisasm` static mix over 2,840 instructions: **64 HMMA, 74 LDSM**, 40 LDG, 46 STS, but
  **533 LOP3, 416 FMUL, 299 IMAD, 274 ISETP, 184 IADD, 136 PRMT, 102 F2FP** — the text is a nibble
  unpack/dequant + softmax stream around a small MMA loop, not an MMA stream. The nibble unpack is
  done **twice per rank per row** (2 head-groups), and the compressed KV is replicated, so the same
  key is dequantized 4× across the pair.
- The FP4 forms are `fp4Store(..., block 16, e4m3=true)` for the compressed KV (`prompt.zig:911`) and
  `block 32`, E8M0 for the index keys (`:907`) → 4.5 and 4.25 bits/element. The window ring is bf16
  (`tri_attn.zig:49`, `wsrc`).

`_index_score_rows` (IH=32, ID=128, BN=64, RB=1, PACKED, KEYS, TMAX), 1 warp, 8,704 B smem,
`cuobjdump`: **REG 250** → 8,000 regs/CTA → **8 CTAs/SM** (8 warps, 12.5 %); static 4,096
instructions with **128 HMMA** vs 844 LOP3 + 586 IMAD + 522 ISETP + 356 PRMT — again dequant-bound.

Dense projections are the other kind of work entirely: `exl3_prefill.zig:1-4` — the trellis is
**decoded to fp16 `W_q [K,N]` on every call** (`unpack_kernel`) and fed to a Triton **bf16** GEMM.
Per chunk and layer that unpack is 13–42 MB per rank (`wq_b` alone 42 MB), i.e. ~70 MB written + read
per layer-chunk, 40 layers, 35 chunks. This is why the dense part is *not* comparable to the FP8 MoE
path (which decodes straight to E4M3 and MMAs in FP8: +21 % prefill, LOCAL §3.26).

## Comparison with the vLLM kit (`sfxnz/...-vLLM-2x-DGX-Spark @ 98341aa`)

- Their attention is **FlashInfer sparse MLA prefill** (`docker/patch/mla_prefill_fused_f8.cu[h]`) with
  a fused inverse-RoPE + MXFP8 F8_128x4 epilogue, and the dense projections go through
  `prefill_mxfp8_cudnn` / `mm_mxfp8` (cuDNN) — i.e. **the same five projections in MXFP8**.
- Their KV is `fp8_ds_mla` (`--kv-cache-dtype fp8`, 8 bits) — **twice our 4.5 bits**. Their KV advantage
  is capacity/planning, not decode bandwidth.
- Their cold prefill 2,684 / 4,059 / 4,499–4,572 tok/s at 4K/16K/64K vs our 2,694 / 2,929 / 2,954 /
  2,698 at 8K/32K/64K/128K (§6.1). The 64K gap (1.53×) coincides with the parts they converted to
  FP8/MXFP8 (projections + attention epilogue) and with `DSV41_DECODER_REPLAY_ROWS=2670` (layers 20–39
  run on kept rows), which is an approximation we do not take.

## Go/no-go and the realistic numbers

| Lever | Assumed gain | Effect on attn | Whole prefill |
|---|---:|---:|---:|
| FP8-KV pack | — | negative (4.5 → 8 bits) | **no** |
| Sparse core 1.5× | optimistic | −12 % at 8K, −10 % at 128K | +2.9 % / +3.2 % |
| Sparse core 2× | needs a different MLA decomposition | −18 % / −15 % | +4.3 % / +4.8 % |
| Indexer 2× (exact, batched rows) | plausible, 4 rows/CTA | −9 % at 128K, 0 at 8K | +2.9 % at 128K |
| **Dense projections FP8 (1.3–1.5×)** | same port as `0075` MoE | −14…−20 % | **+3.5…+5 %** |
| FP8 dense incl. `mix_*` (plan's "10.4 %") | — | — | +6…+8.5 %; the bucket is **~26 %**, not 10.4 % |

**Decision:** do not start an attention/KV branch in this program. The single largest addressable
cost inside `attn` is the bf16 EXL3 projection path, which is the **FP8-dense** branch (separate
approval, per the plan); the largest addressable *attention-specific* cost at long context is the
indexer, and it is worth a kernel rewrite only after a sub-phase timer proves the split. If an
attention branch is approved later, its first commit must be the timer (and the batch-4-rows indexer
tile), not a pack change.

**What would change this verdict:** a prompt-path sub-phase timer showing the sparse core ≥ 50 % of
`attn` at 8K, or the indexer ≥ 30 % at 128K.

## Reproduction (all read-only)

```bash
git clone --depth 1 --branch deepseek-v41-zig https://github.com/bertholomus/TensorFold.git /tmp/tf  # TF_REF fbbc971
sed -n '721,851p' /tmp/tf/zig/src/families/dsv41/prompt.zig
sed -n '620,680p' /tmp/tf/zig/src/families/dsv41/model.zig        # the phase marks
sed -n '1,140p'  /tmp/tf/zig/src/families/dsv41/tri_attn.zig      # sparse_attn shape
sed -n '60,100p' /tmp/tf/zig/src/families/dsv41/tri_index.zig     # indexer shape
sed -n '1,10p'   /tmp/tf/zig/src/families/dsv41/exl3_prefill.zig  # fp16 unpack + bf16 GEMM
grep -h prefill_phases_ms runs/perf/prefill-profile-2026-12-05/*-rank1.log
K=~/.cache/huggingface/tensorfold-dsv41/kit-abe07c7d/kit/aot
python3 -c 'import json;d=json.load(open("'$K'/aot.json"));print([k["consts"] for k in d["kernels"] if k["fn"]=="_sparse_attn_part"][0])'
cuobjdump -res-usage $K/cubins/554541737392*.cubin
nvdisasm -c $K/cubins/554541737392*.cubin | grep -cE '^[[:space:]]+/\*[0-9a-f]{4}\*/'
```
