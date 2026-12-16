<h1 align="center">DeepSeek-V4.1-Flash-1214 EXL3 on 2x DGX Sparks</h1>

<p align="center">
  <img src=".github/hero.webp" alt="DeepSeek-V4.1-Flash-1214 EXL3 on 2x DGX Sparks" width="100%" />
</p>

<p align="center">
  <sub>by <a href="https://x.com/MiaAI_lab">Mia's AI Lab</a></sub>
  <br><br>
  <a href="https://github.com/sponsors/MiaAI-Lab" target="_blank" rel="noopener noreferrer" style="display:inline-block;margin:0 8px;vertical-align:middle;"><img src="https://img.shields.io/badge/Sponsor%20me%20on%20GitHub-181717?style=for-the-badge&logo=githubsponsors&logoColor=white" alt="Sponsor me on GitHub" height="28" style="height:28px;width:auto;vertical-align:middle;border:0;" /></a>
  <a href="https://x.com/MiaAI_lab" target="_blank" rel="noopener noreferrer" style="display:inline-block;margin:0 8px;vertical-align:middle;"><img src="https://img.shields.io/badge/Follow%20me%20on%20X-000000?style=for-the-badge&logo=x&logoColor=white" alt="Follow Mia on X" height="28" style="height:28px;width:auto;vertical-align:middle;border:0;" /></a>
</p>

Serve **DeepSeek-V4.1-Flash** (`EXL3 1.7.1`, `mul1` codebook, `2.92 bpw`) on two NVIDIA DGX Sparks (GB10 `sm_121`, 128 GB unified memory each, linked via dual-rail 200 GbE ConnectX-7 RoCEv2) through an OpenAI-compatible API, using upstream [TensorFold](https://github.com/ashhart/TensorFold) (`dsv41-serve`) with GB10/TP2 optimization patches (`zig/patches-upstream/0001`–`0077`).

- **API:** OpenAI-compatible & Anthropic Messages at `http://<head>:8888/v1` (thinking on/off, tool calling, OpenAI `prediction` copy-drafting, 1214 `tokenize_prompt` control-token boundaries, **vision up to 50 images + video (`video_url`)**, DSpark speculative decoding).
- **Engine:** Upstream [ashhart/TensorFold](https://github.com/ashhart/TensorFold) (`83b5b7f1`, Zig 0.17.0, `sm_121`) + 77 CUDA/Zig patches (`zig/patches-upstream/0001`–`0077`), TP=2 (one rank per Spark) + GPU vision/video sidecar (`dsv41-vision` on rank 0). Patch `0077` ports legacy FP8 E4M3 routed-MoE prefill (`MOE_PREFILL_FP8=1`) onto the upstream `block_prefill_moe`/`x3gm` path.
- **Total KV Cache:** **1,572,864 tokens (1.5M) shared FP8 MLA KV pool** (`fp8_bf16`, `1,790 B/token`, `2.62 GiB/rank`, replicated `KV_SPLIT=0`) with **1,048,576 tokens (1M) native max context per stream** across up to **4 concurrent streams** (`PARALLEL=4`), leaving `~5.2–6.3 GiB` free RAM per Spark after load (including GPU vision sidecar). Optional `TF_CUDA_CARVEOUT=1` with `TF_CUDA_CARVEOUT_MIB` uses the headless GB10 display carveout through the upstream engine path (off by default; legacy live value `2032`; `TF_DRM_CARD` empty auto-detects each rank's card).
- **Versions:** `main` / tag `v1214` serves **DeepSeek-V4.1-Flash-1214** (`mul1` EXL3); for the older **1017** checkpoint (`mcg` EXL3), use `git checkout v1017` (or branch `1017`).
- **One command:** `./start.sh` prepares and starts both ranks; `./stop.sh` stops both cleanly.

---

## Performance

Measured on one pair of **headless** Sparks (neither runs a desktop or GUI) serving **DeepSeek-V4.1-Flash-1214 EXL3 v3**
(`Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw` @ `8aa45ea4`), with both GPUs capped at 2,200 MHz,
the configuration in [`.env.example`](.env.example) at the time of these runs: `CONTEXT=1048576`, `POOL_TOKENS=2097152`,
`TF_CUDA_CARVEOUT=1`/`TF_CUDA_CARVEOUT_MIB=2032`, `PARALLEL=4`, `MAX_TOKENS=32768`, `SESSION_RAM_MIB=512`, `DRAFTS=1`,
FP8 MoE and dense projections on (`MOE_PREFILL_FP8=1`, `PF_DENSE_FP8=1`). Up to 4 streams, drafts on, real prose and code prompts, sparkDash's cells
(measured through the API from another machine):

| Decode, tok/s (aggregate, per stream, TTFT) | 1 stream | 2 streams | 3 streams | 4 streams |
| --- | --- | --- | --- | --- |
| Prose, temperature 0, thinking off, top_k 20 | 68.6 (TTFT 206 ms) | 92.7 total, 49.4 each (TTFT 343 ms) | 117.2 total, 43.4 each (TTFT 468 ms) | 126.5 total, 34.8 each (TTFT 581 ms) |
| Prose, temperature 0.7, thinking on, top_k 20 | 70.6 (TTFT 277 ms) | 96.0 total, 51.2 each (TTFT 277 ms) | 124.8 total, 46.4 each (TTFT 326 ms) | 126.0 total, 35.5 each (TTFT 490 ms) |
| Code, temperature 0, thinking off, top_k 20 | 120.8 (TTFT 270 ms) | 148.4 total, 79.4 each (TTFT 409 ms) | 148.4 total, 54.7 each (TTFT 482 ms) | 151.7 total, 43.5 each (TTFT 544 ms) |
| Code, temperature 0.7, thinking on, top_k 20 | 73.0 (TTFT 362 ms) | 92.6 total, 52.3 each (TTFT 389 ms) | 101.9 total, 42.0 each (TTFT 530 ms) | 119.6 total, 37.7 each (TTFT 571 ms) |

| Prefill, prompt tokens | 1K | 2K | 4K | 8K | 16K | 32K | 64K | 128K | 256K |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| tok/s | 3,483.4 | 3,599.3 | 2,921.2 | 3,091.7 | 3,143.7 | 3,132.5 | 3,028.6 | 2,805.1 | 2,443.9 |
| TTFT | 552 ms | 827 ms | 1.66 s | 2.91 s | 5.47 s | 10.72 s | 21.90 s | 46.99 s | 107.53 s |
| Prompt tokens counted | 1,045 | 2,068 | 4,114 | 8,219 | 16,402 | 32,792 | 65,554 | 131,096 | 262,166 |

The 1K and 2K prefill results are low confidence.

---

## Requirements

- **Two DGX Sparks** (GB10, 128 GB unified memory each): ~99 GiB EXL3 weights + ~4.4 GiB FP8 KV pool per Spark (~6.2 GiB free RAM after load).
- **Matched GPU clocks** on both Sparks (`nvidia-smi -lgc 0,2200`).
- **Direct ConnectX-7 QSFP link** with IPv4 addresses on both PCIe twin interfaces (dual-rail RoCEv2, GID 3).
- **Key-based SSH** from head (`spark5`) to worker (`spark6`), Docker with NVIDIA Container Toolkit on both, and local NVMe storage for weights + packed Engram shards on both Sparks.
- **Disk and downloads:** ~390 GiB downloaded to the head — the EXL3 checkpoint (`198 GiB`, kept in full on **both** Sparks; each rank loads ~99 GiB of it) and Engram shards 47 & 48 (`~189 GiB`, head only). Packing adds ~94 GiB per Spark, and the head briefly stages the worker's ~94 GiB pack as well, so allow ~600 GiB free on the head and ~300 GiB on the worker.
- **Hugging Face CLI** (`hf`) on the head: `pip install -U huggingface_hub` (in a virtualenv where the system Python is externally managed).

---

## Quick Start

```bash
git clone https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks.git
cd DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks
cp scripts/local.sh.example scripts/local.sh
# Edit scripts/local.sh: set WORKER, FABRIC_PEER, MODEL_DIR, WORKER_MODEL_DIR
# Optional: copy the headless reference env (MOE_PREFILL_FP8=1, TF_CUDA_CARVEOUT=1, TF_CUDA_CARVEOUT_MIB=2032; set TF_CUDA_CARVEOUT=0 if the Spark has a display)
cp .env.example .env
# Download the EXL3 mul1 checkpoint (198 GiB) to MODEL_DIR on the head; prepare.sh does not fetch it, only syncs it to the worker
hf download Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw \
  --local-dir ~/models/hf/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw
./scripts/prepare.sh   # builds Docker image (0001-0077), syncs weights, downloads (~189 GiB) and packs Engram, generates sm_121 AOT assets
./start.sh             # launches rank 1 on worker, rank 0 on head, runs smoke test

# Or serve the DERISKED EXL3 variant (reuses the same packed Engram shards):
hf download Mia-AiLab/DeepSeek-V4.1-Flash-1214-DERISKED-EXL3-v3-2.9bpw \
  --local-dir ~/models/hf/DeepSeek-V4.1-Flash-1214-DERISKED-EXL3-v3-2.9bpw
DERISKED=1 ./scripts/prepare.sh && DERISKED=1 ./start.sh
```

Common operations:

```bash
./start.sh restart                                 # restart both ranks
./stop.sh                                          # stop both ranks and free GPU memory
docker logs -f dsv41-1017-exl3-tf                  # rank 0 logs
ssh <worker> docker logs -f dsv41-1017-exl3-tf     # rank 1 logs
python3 tools/bench.py --suite decode,multi --streams 4
```

---

## Main Settings

Settings load in order: environment → `scripts/local.sh` → `.env` → defaults in [`scripts/config.sh`](scripts/config.sh).

| Setting | Default | Description |
| --- | --- | --- |
| `WORKER`, `FABRIC_PEER` | *(set in `local.sh`)* | Worker SSH target and ConnectX-7 IPv4 address |
| `DERISKED` | `0` | `0`: [`Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw`](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw); `1`: [`Mia-AiLab/DeepSeek-V4.1-Flash-1214-DERISKED-EXL3-v3-2.9bpw`](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-DERISKED-EXL3-v3-2.9bpw) (isolated caches + `SERVED_NAME=...-DERISKED`, reuses packed Engram shards) |
| `MODEL_DIR`, `WORKER_MODEL_DIR` | `~/models/hf/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw` | Local EXL3 `mul1` checkpoint directory on each Spark (`...-DERISKED-EXL3-v3-2.9bpw` when `DERISKED=1`) |
| `CONTEXT` | `1048576` | Max context window per stream (**native 1M**) |
| `POOL_TOKENS` | `1572864` | **Total shared FP8 MLA KV pool (1.5M tokens**, `1,790 B/token`, `2.62 GiB/rank`, `KV_SPLIT=0`) |
| `PARALLEL` | `4` | Concurrent streams sharing the 1.5M KV pool |
| `SESSIONS`, `SESSION_SLOTS` | `1`, `1` | Prefix KV caching across all `PARALLEL` live slots (`TF_DSV41_SESSION_SLOTS=1`, `256 MiB` RAM + `64 GiB` NVMe `/sessions`) |
| `VISION`, `VISION_ON_WORKER`, `VISION_MAX_IMAGES` | `1`, `0`, `50` | GPU vision/video sidecar (`dsv41-vision`, up to 50 images/video frames, 40K visual tokens; set `VISION_ON_WORKER=1` to run on the worker over CX7 and balance head/worker RAM) |
| `KV_SPLIT` | `0` | Replicated compressed MLA KV (`0` eliminates 8 KV exchanges/round) |
| `DRAFTS` | `1` | DSpark speculative decoding (`DSPARK_WIDTH=5`, `DSPARK_NARROW=3`, `DS_COMPACT=1`, `MARKOV_FP8=1`) |
| `COPY_DRAFTER`, `COPY_FIRST`, `PREDICTION` | `1`, `1`, `1` | Priced suffix copy-drafting, DSpark skip on copy hits, and OpenAI `prediction` support (`PREDICTION_MAX=65536`) |
| `EXPERT_TOPP` | `0.85` | MoE top-p expert pruning |
| `PF_DENSE_FP8` | `1` | Native `sm_121` FP8 Tensor Core (`QMMA.16832`) EXL3 `mul1` dense prefill |
| `MOE_PREFILL_FP8` | `1` | FP8 E4M3 routed-MoE prefill (`TF_DSV41_MOE_PREFILL_FP8`, patch `0077`): ragged routed widths run per-width FP8 groups; shared expert stays on its stored-projection group; first calls self-check vs bf16 and disarm on failure; `0` = bf16 |
| `TF_DSV41_MOE_PREFILL_FP8_PROFILE`, `_DEBUG`, `_VERIFY` | *(unset)* | Optional patch `0077` engine diagnostics forwarded by `config.sh` when set: profile both paths on every prompt MoE call, log the first prep work-list, or set the self-check call count |
| `TF_CUDA_CARVEOUT`, `TF_CUDA_CARVEOUT_MIB`, `TF_DRM_CARD` | `0`/*(empty)*, `1792`, *(empty)* | Optional headless GB10 framebuffer-reserve KV carveout (upstream engine env): `TF_CUDA_CARVEOUT=1` enables it (`0`/empty off), `TF_CUDA_CARVEOUT_MIB` is whole 16 MiB steps up to 2032 (legacy live `2032`, engine default `1792`); empty `TF_DRM_CARD` auto-detects each rank's nvidia `/dev/dri/cardN` from `/dev/dri/by-path`, or set a `/dev/dri/cardN` for both ranks. |
| `THINKING`, `REASONING_EFFORT` | `1`, `high` | Default reasoning mode |
| `FLOOR_GIB`, `FLOOR_HARD_GIB`, `SERVE_DIP_GIB`, `MEMGUARD_GIB` | `3.5` / `2.0` / `2.0` / `2.0` | Memory admission floors, serve-dip reserve (`4.0 GiB` post-boot required), and `memguard` watchdog |
| `HOST`, `PORT`, `SERVED_NAME` | `0.0.0.0`, `8888`, `DeepSeek-V4.1-Flash-1214` | API bind address and served model name |

---

## Troubleshooting

- **`prepare.sh`: `MODEL_DIR does not exist`** — the EXL3 checkpoint is not downloaded by `prepare.sh`. Fetch it with the `hf download` line in [Quick Start](#quick-start) (or point `MODEL_DIR` at where it already is), then re-run `./scripts/prepare.sh`; finished steps are skipped.
- **Engram download: `PermissionError` under `~/.cache/huggingface/hub/.locks`** — an earlier container wrote that cache as root. Set `HF_CACHE` in `scripts/local.sh` to a directory you own (for example `HF_CACHE=$HOME/.cache/dsv41-hf`) and re-run `./scripts/prepare.sh`.
- **`start.sh`: `PoolDoesNotFit` after the weights load** — each rank checks `MemAvailable - pool - measured boot growth - SERVE_DIP_GIB >= FLOOR_HARD_GIB` and both ranks exit (code 70) when either fails; the failing rank's `error: kv:` line shows the numbers. First stop anything else holding memory on either Spark (another model server, also one with a Docker restart policy). If it still does not fit (for example with a desktop session on the head), lower `POOL_TOKENS` (e.g. `1048576`) or set `VISION_ON_WORKER=1` in `scripts/local.sh`. You can also cap graph memory growth with `GRAPH_FLOOR_GIB=3.5` and `GRAPHS_MAX=24`. Boot growth varies by about a GiB between launches, so treat the "largest that does" hint as approximate.
- **`TF_CUDA_CARVEOUT` carveout fails to open** — the upstream `TF_CUDA_CARVEOUT` DRM path needs a headless Spark (no connected display using the card) and the nvidia `/dev/dri/cardN` node. Set `TF_CUDA_CARVEOUT=0` to disable it, or set `TF_DRM_CARD=/dev/dri/cardN` explicitly if the by-path lookup picks the wrong node; `start.sh` logs the resolved card per rank before launch.

---

## Repository Layout

```text
start.sh, stop.sh            start and stop both TP2 ranks
scripts/config.sh            all settings and defaults
scripts/nodes.sh             SSH worker helpers, CX7 dual-rail RoCE detection
scripts/prepare.sh           Docker build, weight sync, Engram packing, sm_121 AOT assets
scripts/generate_assets.sh   engram-token-map.bin, rope.bin, and Triton AOT cubin builder
scripts/memguard.sh          OOM memory watchdog on both Sparks
zig/Dockerfile               reproducible Zig 0.17.0 + CUDA sm_121 build
zig/patches-upstream/        patches 0001-0077 applied onto ashhart/TensorFold @ 83b5b7f1
tools/vision/                DeepSeek-V4.1 ViT+Aligner + PyAV video frame extraction sidecar
tools/                       bench.py, validate.py, smoke.py, exact.py, needle.py
```

---

## License & Credits

- Recipe scripts and patches: Apache-2.0 ([`LICENSE`](LICENSE), [`NOTICE`](NOTICE)).
- Built on **[DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai)** (MIT), **[ExLlamaV3](https://github.com/turboderp-org/exllamav3)** by turboderp (MIT), and **[TensorFold](https://github.com/ashhart/TensorFold)** by Ash Hart and contributors (Apache-2.0). Full contributor list in [`CREDITS.md`](CREDITS.md).
