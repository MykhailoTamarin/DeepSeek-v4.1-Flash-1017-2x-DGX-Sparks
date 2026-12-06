# Sparse core: next-phase design (from the `0080` attribution)

Phase B's timer (`0080`, `runs/perf/next-levers-2/phase-b/REPORT.md`) puts the FP4 sparse core at **27.5 % of
`attn` and 8.0 % of the pass at 128K** (116 ms a chunk), 37 % of `attn` at 8K. This note is the evidence and the
design for the kernel that would replace it; no kernel is written yet.

## What the served kernel is

The prompt path runs **one** AOT Triton launch a layer: `_sparse_attn_part` with `FINAL=1, PACKED=1, RING=0,
SPLITS=1, H=32, HB=16, HD=512, BN=32, NBLK=20`, 4 warps, 50,176 B of shared, grid `(rows, H/HB)` = 8,192 CTAs a
chunk at 4,096 rows. Per row it reads the 128 window keys (bf16) and the 512 picked compressed keys (FP4: 256
codes + 32 scales a row), 640 keys a row.

## Roofline (measured, 128K)

- Work a layer: 4,096 rows x 640 keys x 32 heads x 512 dims x 2 (scores + the weighted sum) = 86 G MAC = 172
  GFLOP; x 40 layers = 6.9 TFLOP a chunk.
- Measured 116 ms a chunk -> **59 TFLOPS effective**, i.e. ~24 % of the pair's bf16 tensor-core peak.
- Static SASS of the NBLK=20 cubin (`cuobjdump -sass`): **64 `HMMA.16816.F32.BF16`**, 528 `LOP3`, 299 `IMAD`,
  274 `ISETP`, 268 `FMUL`, 136 `PRMT`, 102 `F2FP`, 8 `MUFU.EX2` + 2 `MUFU.RCP`. The keys are FP4 on disk but
  are dequantized to **bf16** and multiplied at bf16 rate; the dequant is the integer half of the mix.

## Why a 2x is a kernel, not a knob

- The kit has exactly one shape family for `_sparse_attn_part` (H=32, HB=16, HD=512, BN=32, 4 warps); the
  variants differ only in `NBLK`/`RING`/`PACKED`/`KEY` consts. There is no `HB=8`, `BN=64` or FP8 variant to
  select, and the Triton source is not in the repo or the image, so no new variant can be compiled here.
- Pre-dequantizing the compressed cache to bf16 is a wash: 64 MB a layer (64K keys x 512 x 2 B) x 40 layers =
  2.7 GB a chunk (~5-10 ms) to remove ~12-25 % of a 116 ms kernel, not the 2x.
- The two levers that can give 2x are both inside the kernel: **occupancy** (4 warps a CTA, 2 CTAs/SM = 12.5 %
  warp occupancy, REG 255) and **the MMA dtype** (FP4/FP8 keys against bf16 Q instead of dequantize-to-bf16).

## Proposed kernel (`tf_sparse_attn`, prompt case)

A CUDA kernel replacing the one AOT launch for `rows > 16`, `FINAL=1` (the same call the prompt path makes):

1. one CTA a (row, 16-head group), keys streamed in 32-key blocks from L2 (the chunk's 640 keys are ~0.65 MB
   bf16 / 0.33 MB FP4 and stay resident), `cp.async` double-buffered;
2. FP4 keys dequantized **once a block into shared** and reused by all 16 heads (the current kernel's per-head
   dequant is the integer mix above); per-head scales folded after the MMA;
3. `mma.sync.m16n8k32.e4m3` on the dequantized keys (or `e4m3` Q too) with fp32 accumulate: the score is
   16 heads x 32 keys x 512 dims;
4. online softmax (one `EX2` a score, as now) with the sink added to the first block, matching the Triton
   kernel's `logsumexp` order;
5. the weighted sum in the same MMA (P·V, V = the same latents), out bf16.

Gates: a standalone harness against the AOT kernel on real cache tensors (cos/rms on the output), the engine's
own first-call self-check vs the AOT path, `validate`/`toolcheck`/`needle`, then the same-image A/B.

Expected: 1.5-2x on `a_core` -> **+4-5 % at 128K, +3-4 % at 8K** if it lands; effort is the multi-day class of
`0079` (kernel + tuning + A/B), not a config change.
