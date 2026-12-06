# Status and measurements

What was checked on a pair of Sparks, and how it was measured. The headline decode and prefill numbers are in the [README](../README.md#performance).

## What is checked

- `DRY_RUN=1 ./start.sh` prints the link it found (on a pair of Sparks) and both ranks' docker commands; `./stop.sh`
  and `scripts/*.sh` pass `bash -n`.
- The kit's RoPE tables, made from this checkpoint's `config.json`, match the kit's recorded sha256 (4 of 4), and the
  token map made from its `tokenizer.json` is byte for byte the one the kit's Engram fixtures were recorded with.
  `scripts/prepare.sh` checks both on every run. The checkpoint holds all 43 `gate.bias_vl` tensors (F32) the image
  routing bias is made from.
- `zig/Dockerfile` builds (the image of 29 October 2026, `tensorfold-dsv41:exl3-tp2-7d71dcdf7f2f`, 24.9 GB, about 6 minutes of Zig compiling on a
  Spark): `tensorfold-native`, `tf-dsv41-lanes`, `tf-dsv41-rank-cache` and the three inputs' scripts are in it.
- On the pair, with that image (29 October 2026, engine `fbbc971` and the 33 patches, `TF_FILL_CHUNKS=4 TF_FILL_FIRST=4
  TF_FILL_CUT_IN=8192`): the replies of the 39 prompts of `tools/exact.py` (through 100,000 tokens, cached resumes, 8 concurrent
  against the same 8 alone) are identical to the previous image's; `tools/validate.py` passes (text, thinking, tool call, tool
  result, image, a 21,875-token prompt, 8 of 8 concurrent replies equal to their solo runs); two 30K-token cold prompts at once
  with short requests arriving during both (1.2-3.5 s each) and a client leaving mid-prompt leave the pair healthy; a short
  request sent 8 s into a 70K-token cold prompt takes 3.84 s (26 s without the `TF_FILL_*` switches).
- On the pair, with `tensorfold-dsv41:exl3-tp2-9d0f4a04af7f` (2 November 2026, engine `fbbc971` and the 34 patches with `0046`, 24.9 GB,
  the recipe's default settings): `tools/claims/0046-server-get-delete-body-discard.sh` exits 0. On `7d71dcdf7f2f` it exits 1: the request
  after a body-carrying `GET` answers `501 Unsupported method ('probe=0044&scanner=1GET')`. The replies of the 39 prompts of
  `tools/exact.py` are identical to those of `7d71dcdf7f2f`, recorded the same day with the same settings; `tools/smoke.py` passes, and so
  does `tools/validate.py` (its video check skipped: no PyAV where it ran). After the load, 6.3 GiB was available on the head and 8.0 GiB on
  the worker. Chunked and malformed bodies were not tried, replies were not compared with `DRAFTS=0`, and speed was not re-measured.
- `tf-dsv41-rank-cache` plans the TP=2 split: run on a copy of the real headers (tensor bytes left out) of an earlier 43-shard
  2.9 bpw EXL3 checkpoint with the same tensor widths, it gives each rank 143,770 entries and 98.9 GiB, the ~98 GiB a
  Spark the weights need. (Not re-run on the 39-shard checkpoint.)

## Measurements

Speculative decoding's speed depends on how well the drafts guess, and repetitive filler (a word or a sentence repeated
to reach a length) is far easier to guess than real text: comparing two packs or two settings on filler moved the
measured speed by 30-60 % where natural prompts moved it by about 0 % (issue #92). Compare on natural prompts, and give
the draft acceptance rate next to the speed.

Served and measured on one pair of Sparks (the head also runs a desktop and ~18 small containers; the worker is otherwise
idle). Two sets of numbers, from two tools: sparkDash (the README's tables) and `tools/bench.py`.

An earlier sparkDash run, with one Spark's GPU locked at 1,800 MHz (the other at 2,200), read prose 74.6 and code 108.1
tok/s for one stream, 140.6 and 152.7 for four, and prefill 2,008-2,062 tok/s from 4K to 64K prompts (1,877 at 256K).

**`tools/bench.py`** (thinking off, temperature 0, random-word prompts so no prefix cache is hit and the drafter has little
to predict; medians of one or two repetitions, so differences of a few percent are noise):

| | Result |
| --- | --- |
| Prefill, 2K / 8K / 30K / 100K-token prompts | ~1,500-1,600 / ~1,960 / ~2,000 / ~1,950 tok/s (TTFT 1.2 s / 3.9 s / 14.4 s / 49 s) |
| Decode, 1 stream | 55-61 tok/s |
| Decode, 4 streams together | 113-117 tok/s |
| Drafting (DSpark) | ~2.2-2.4 tokens a round on random-word prompts (about 50 of 88 and 58 of 93 drafted tokens accepted) |

The lower `bench.py` decode numbers are the prompt, not the engine: real text drafts much better than random words.
`bench.py` talks to `--url`, else `API_URL`, else `PORT` from the environment, else a literal `PORT` assignment in `scripts/local.sh` (8888 otherwise), so it
follows a pair that moved the server off the recipe's default port.

### Ladder checkpoints (`0074`)

`0074` keeps a prompt-cache state every 64K tokens during a long cold pass, so a client that cancels mid-prefill resumes from its last rung instead of restarting from 0. Measured on this pair with both GPUs capped at 2,200 MHz (current 2,190/2,184 MHz), `CONTEXT=1048576`, `POOL=2236416`, `PARALLEL=4`, `MAX_TOKENS=65536`:

| 251,121-token prompt, client aborted at 90 s | develop | `0074` |
| --- | --- | --- |
| retry resumes at | 0 | 196,608 |
| cached tokens | 0 | 196,608 |
| retry TTFT | 108.58 s | 25.05 s |
| retry prefill | 2,313 tok/s | 54,513 tokens at 2,176 tok/s |

The retry is **4.34x faster**. Rungs were banked at 64K/128K/192K. Method: `tools/bench.py --suite prefill --prefill-sizes 262144 --salt ladder-ab`; the first request was aborted at 90 s by closing the socket (`bench.py`'s `--timeout` is a socket read timeout and does not cancel the engine request), then the same salt was retried after 5 s. Rank 0 logged `resumed at 196608`, `kept 1`; `/metrics` `prompt_tokens_cached_total` went 0 -> 196,608.

Clean prefill on fresh servers, salt `clean-ab-2`, 3 reps, all cached 0:

| tok/s | 8K | 32K | 64K | 128K |
| --- | ---: | ---: | ---: | ---: |
| develop | 2,206 | 2,396 | 2,414 | 2,331 |
| `0074` | 2,207 | 2,402 | 2,418 | 2,335 |
| delta | +0.07% | +0.3% | +0.15% | +0.2% |

Decode and multi-stream: 59.34 -> 60.47 tok/s at one stream, 60.60 -> 60.88 at two, 69.37 -> 71.23 at four, aggregate 117.46 -> 120.63. These deltas (+0.5% to +2.7%) are at the scale of the pair's run-to-run noise (develop-vs-develop was -2.6% to +1.4% prefill and -1.8% decode), so they are not claimed as a gain. `tools/exact.py` was 36/36 identical; `toolcheck` and `validate` passed; no memguard, OOM or pair-broken events.

### Candidate pool mask bits (`0075`)

`0075` stores the candidate pool's per-row block mask one bit a block (`u32 [cap, ceil(pool_ms/32)]`) instead of one
byte a block, so the prompt pass's mask shrinks 8x. Measured on this pair (`POOL=2236416`, window 1,048,576,
`chunk_rows=4096`, 65 patches, spill 64, NCCL bundle, `PARALLEL=4`):

| | 64 patches (`9a3a1f100bf5`) | `0075` (`5f093eacf193`) |
| --- | ---: | ---: |
| pool mask buffer | 512 MiB | 64 MiB |
| pass scratch (buffers / shared regions) | 4,702 / 1,913 MiB | 4,253 / 1,800 MiB |
| arena | 3,053 MiB | 2,940 MiB |
| MemAvailable after load | 9.8 GiB | 10.2 GiB |

The mask covers the window (`request_cap` 1,048,576 -> 131,072 blocks of 8), not `POOL`, so it is 512 MiB and not the
1.07 GiB the patch first assumed; shared region 1 is also shared with the keys (128 MiB) and Engram's scratch, which is
why the arena moves by 113 MiB rather than by the mask's 448 MiB. Cold prefill on fresh servers, salt `0075-ab`, 3
reps, all cached 0:

| tok/s | 8K | 32K | 64K | 128K |
| --- | ---: | ---: | ---: | ---: |
| 64 patches | 2,247 | 2,413 | 2,436 | 2,262 |
| `0075` | 2,235 | 2,409 | 2,424 | 2,256 |
| delta | -0.54% | -0.19% | -0.48% | -0.29% |

`tools/exact.py` was 44/44 identical (same salt and shapes); `toolcheck` and both smoke replies passed. The two new
kernels were checked against the u8 pair they replace and a CPU reference on 10 shapes (plain, masked, -inf blocks,
ties, zeros, `nb` under 32 and not a multiple of 32): 40/40 checks, 0 differences. `zrec_torchlab.py`'s reference half
needs the `tensorfold.families.deepseek_v41` Python package, which neither the repo nor the image carries, so that
script's u8 case could not be run either.

These need **Engram's tables on local disk on both Sparks**: with the head reading them over NFS (`HEAD_ENGRAM_DIR` unset
and a remote `HF_CACHE`) a random 4 KiB read took ~940 us against ~90 us from local disk, and prefill was ~690-890 tok/s.
BertholomusAI's figures for the earlier checkpoint on two Sparks (decode 89.8 / 59.0 / 106.6 tok/s for code / prose /
structured, 4 streams 118.9 tok/s together, prompts at ~2,400 tok/s up to 128K) are the reference these are compared with:
with real prompts decode is above them (one stream: prose 80.7 against 59.0, code 118.1 against 89.8; four streams:
154.0 for prose and 166.1 for code against 118.9), and prefill is ~10-11% under them from 8K to 64K prompts (~2,136-2,155 against ~2,400 tok/s).

A needle-in-a-haystack test at `CONTEXT=524288` (`tools/bench.py --suite needle`, a passphrase hidden at 10%, 50% and 90%
depth of a 479,012-token prompt) found it 3 of 3 times; each prefill took ~280 s (~1,710 tok/s). The head's lowest free
memory during it was 2.67 GiB, 0.17 GiB above the 2.5 GiB floor `memguard` was set to, so a 512K window is the practical
limit for a head that carries ~6 GiB of other software. A reported run at `CONTEXT=655360` (issue #17; 4.9 GiB free after the load on
a head with its other services stopped) fell under the 2 GiB floor for the 4 s `MEMGUARD_HOLD_S` and had rank 0 killed on a turn
that took a cache-hit history from 408K to 464K tokens: the head's free memory falls as a history grows (see the CHANGELOG: 6.5 GiB after
the load, 4.9 at 159K tokens, 4.2 at 261K), and a larger `CONTEXT` only allows longer histories than the head can carry. Keep `CONTEXT` at 524288 or less on
such a head, or free more of its memory first. A 100K-token prompt also ran without errors at the full
1,048,576-token window (3.14 GiB free at the lowest) and at 524,288 tokens.

### FP8 dense MLA projections (`0079`)

`0079` runs the five MLA projections' prompt GEMM (`wq_a`, `wkv`, `wq_b`, `wo_a`, `wo_b`) on FP8 E4M3 tensor
cores: a 128-row x 128-column tile (`mma.sync.m16n8k32`, 3-stage k64 `cp.async`, 2 CTAs/SM) that decodes the EXL3
`mul1` trellis in place, the per-row quantized rows in the `perm_a_16` fragment order, and the bf16 path's
`had_ff_post` epilogue times the row scale. The first two calls self-check against bf16 (`cos >= 0.996`,
`rms <= 0.08`) and disarm on any error. Measured on this headless pair (image `19456b52ec91`, the same image with
`TF_DS_LINEAR_FP8=0` vs `1`, salt per boot, all runs cached 0, spill 64, NCCL bundle, 2,190/2,184 MHz):

| tok/s | 8K | 32K | 64K | 128K |
| --- | ---: | ---: | ---: | ---: |
| `TF_DS_LINEAR_FP8=0` | 2,688 | 2,918 | 2,943 | 2,688 |
| `TF_DS_LINEAR_FP8=1` | **2,882** | **3,078** | **3,050** | **2,754** |
| delta | +7.2% | +5.5% | +3.6% | +2.5% |

Decode C1/m1/m2/m4 58.8/60.2/87.0/117.5 vs 59.3/59.9/85.1/118.9 tok/s; short TTFT 197/237/231 vs 207/240/257 ms.
KV 1,901 MiB display / 0 host and `POOL=2,236,416` unchanged; arena 3,073 MiB (the FP8 workspace is 20 MiB +
16 KiB, allocated only when the switch is on). Self-check `cos` 0.999846, `rms_rel` 1.755e-2 on both ranks;
`validate` 8/8, `toolcheck` OK, `needle` 194,871 tok correct (71.8 s vs 74.6). Not bit-exact. The dense trellises
are 5 bits a value on layers 1-39, 6 on layer 0 and 4 on DSpark. Rollback: `TF_DS_LINEAR_FP8=0` and a restart.

### Prompt sub-phase attribution (`0080`)

`0080` splits the prompt pass's `attn` bucket for `RANK1_PROFILE=2`. Measured on this pair (image
`e67936a3ac59`, `TF_DS_LINEAR_FP8=1`, one size a boot, one cold prompt each, `cached=0`; per-chunk means,
`--profile 2` so the absolute rates are inflated):

| `attn` sub-phase | 8K | 64K | 128K | share of `attn` at 128K |
| --- | ---: | ---: | ---: | ---: |
| `a_in` (wq_a+wkv+q-norm) | 16.1 | 35.6 | 38.8 ms | 9.2% |
| `a_q` (wq_b+RoPE) | 16.5 | 31.2 | 33.5 ms | 7.9% |
| `a_x` (keys + compressor) | 3.0 | 6.1 | 6.7 ms | 1.6% |
| `i_p` (index query/rows) | 3.1 | 5.8 | 6.4 ms | 1.5% |
| `i_s` (index scores/top-k) | 5.8 | 55.5 | 123.9 ms | 29.3% |
| `a_core` (FP4 sparse core) | 51.2 | 106.7 | 116.4 ms | 27.5% |
| `a_woa` (scatter, wo_a, wo_b) | 41.7 | 90.1 | 97.7 ms | 23.1% |

`attn` is 20.6/25.6/29.1 % of the chunk at 8K/64K/128K; of the pass at 128K the indexer is 8.5 % and the
sparse core 8.0 %. The indexer scales with the history (scores x21 from 8K to 128K), the sparse core x2.3.
Verdict in `runs/perf/next-levers-2/phase-b/REPORT.md`: the indexer's scores are a tensor-core GEMM at ~142
TFLOPS on FP4 keys; the sparse core is the dequant/softmax-bound target for a kernel.

**Engine patches** (`zig/patches/`; `zig/patches/README.md` lists them). The indexer split runs by default in chunks ending at token 131,072 or later; idle RDMA back-off is also enabled. EAQ v1.1's mixed-pack loader (`0024` + `zig/patches-inputs/0001`), its BF16 -> f32 widen (`0025` + `zig/patches-inputs/0002`) and its plain-linears row padding (`0026`, `TF_DS_PLAIN_ROWS`) are automatic. The recorded token-hash checks cover 31 prompts through 100,000 tokens, cached resumes and four concurrent streams. Each switch is a `TF_DS_*` or `TF_RDMA_*` variable, which
`start.sh` gives to both ranks, and each was tested on its own:

| Switch | Result |
| --- | --- |
| `TF_DS_CACHE_PLACEMENT=1` (gone) | Measured on the earlier pin: in the three-conversation scenario conversation B's second turn used to miss the prompt cache and re-read its whole 6K-token prompt; with the patch it reused 4,096, with an identical reply. The pin is now `629c524`, whose engine places kept states itself (a conversation sharing a prefix copies the shared rows to a free extent); the patch was removed and the scenario was not re-measured on it. |
| `TF_DS_ENGRAM_LANES=2` (gone) | A second I/O ring for the prompt's Engram reads; it was bit-identical but prefill 1.5-2.6% *slower* from 8K to 131K. Since the pin moved to `fbbc971` the engine's own `TF_DS_ENGRAM_LEAD=1` (`9673a5e`) reads each Engram layer's prompt rows a chunk ahead on a reader of its own, on the same second ring, and `0002` is gone. |
| `TF_DS_IDX_SPLIT` (unset: from 131,072 tokens) | Splits the prefill indexer's rows between the two ranks and all-gathers their selections. Bit-identical. The indexer's work grows with the history and the gather's does not, so it pays only in long prompts: with the switch unset it runs in chunks that end at 65,536 compressed keys or more (token 131,072 of a ratio-2 layer) and below that the replicated loop runs as before. Cold prefill against the image without it, three alternating pairs each: **+4.25% at 256K** (1,976 to 2,060 tok/s) and **+7.46% at 400K** (1,874 to 2,014 tok/s, TTFT 213 to 198 s); 8K/32K prefill, decode and four streams within 0.9%. `1` splits every eligible chunk (earlier: no measurable gain up to 128K), any other value turns it off. Both ranks must agree or the pair hangs: `start.sh` gives the variable to both. |
| `TF_RDMA_IDLE_S` / `TF_RDMA_NAP_US` (on by default) | The RDMA gather's proxy naps when the engine is idle instead of spinning a core on each rank (the logic of [TensorFold PR #27](https://github.com/bertholomus/TensorFold/pull/27), ported to the Zig ring). Recipe defaults: 2 s quiet, then 500 µs between looks; the patch's engine fallback is 100 µs if `TF_RDMA_NAP_US` is unset. `TF_RDMA_IDLE_S=0` restores the stock always-spinning proxy. A decode round's gathers never see a nap. Measured on this pair with 100 µs: 11.2% (rank 0) and 8.8% (rank 1) idle, against ~100% before; at 500 µs the wake rate falls 5x, putting the proxy at about 2% a rank, with at most 0.5 ms on the first gather after a quiet spell. |

Two limits of BertholomusAI's engine, reported in issues [#2](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/issues/2) and
[#3](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/issues/3), are patched here (`zig/patches/0005`, and `0006` until the pin moved to `fbbc971`, whose `3de79d8` does it), and measured on the pair
(engine `629c524` + patches; the replies of 31 `tools/exact.py` prompts, 4 concurrent among them, are identical to the previous image's):
- **A prompt pass no longer freezes the other streams** (`0005`, by Coinupbtc, pull request #5; `PREFILL_INTERLEAVE_MS`, 250 by default, 0 turns it off): between two
  chunks of a long prompt pass, the streams already live get decode rounds and their cancels are taken. A 120K-token cold prompt used to leave a decoding
  stream without a token for 90 s; now its longest gap is 1.3 s, and a cancel is answered 0.74 s after the client leaves, in the middle of the other
  prompt's pass. The cold prompt itself takes about 10 % longer (99 s against 91 s).
- **A prompt with pictures resumes and keeps prompt states** (`0006`, the engine's own `3de79d8` since `fbbc971`; `TF_DS_IMAGE_CACHE=0` turns it off): the cache keys the pictures' positions by the
  picture's content. With a picture first and 27K tokens after it, turn 2 resumed 26,624 tokens in 0.8 s (cold: 14 s); another picture with identical text was
  cold, and the first picture again hit with a byte-identical reply.
`ENGINE=jl` interleaves prompt pieces with other slots' decode (`TF_DSV41_PREFILL_PIECES`); its image prompt reuse was not tested here.

What is **not** checked: video input (`tools/validate.py` skips it where PyAV is missing); other cabling, hardware or a head with
less memory to spare; days of uptime; the spill tier and KV sharding on the current image (both are off in the deployment it was
checked in); and the engine's behaviour at the memory floor under heavy concurrent long prompts (the watchdog exists because
that can freeze a Spark; see [Memory and safety](memory-and-safety.md)).
