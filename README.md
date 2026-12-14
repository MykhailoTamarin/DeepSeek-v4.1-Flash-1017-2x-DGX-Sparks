<h1 align="center">DeepSeek-V4.1-Flash-1214 EXL3 on 2x DGX Sparks with TensorFold</h1>

<p align="center">
  <sub>by <a href="https://x.com/MiaAI_lab">Mia's AI Lab</a></sub>
  <br><br>
  <a href="https://github.com/sponsors/MiaAI-Lab" target="_blank" rel="noopener noreferrer" style="display:inline-block;margin:0 8px;vertical-align:middle;"><img src="https://img.shields.io/badge/Sponsor%20me%20on%20GitHub-181717?style=for-the-badge&logo=githubsponsors&logoColor=white" alt="Sponsor me on GitHub" height="28" style="height:28px;width:auto;vertical-align:middle;border:0;" /></a>
  <a href="https://x.com/MiaAI_lab" target="_blank" rel="noopener noreferrer" style="display:inline-block;margin:0 8px;vertical-align:middle;"><img src="https://img.shields.io/badge/Follow%20me%20on%20X-000000?style=for-the-badge&logo=x&logoColor=white" alt="Follow Mia on X" height="28" style="height:28px;width:auto;vertical-align:middle;border:0;" /></a>
</p>

Serve **DeepSeek-V4.1-Flash-1214** from two NVIDIA DGX Sparks (GB10, 128 GB each, linked by their ConnectX-7 ports)
through an OpenAI-compatible API, with the full **1,048,576-token window**, **image input**, tool calling, thinking on
or off, and **DSpark** speculative decoding from the checkpoint's own draft blocks, using
[TensorFold](https://github.com/ashhart/TensorFold)'s native Zig engine and the 2.9 bit EXL3 quantization
[`Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw`](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw)
(~198 GiB, 41 shards, `mul1` EXL3 v3; Engram's tables are the unquantized shards 47/48 of its 1214 base model).
The earlier 1017 EAQ v1 pack remains available by setting `MODEL_ID=Mia-AiLab/DeepSeek-V4.1-Flash-1017-EXL3-EAQ-v1-2.9-bpw`.

- **API:** OpenAI-compatible, model id `DeepSeek-V4.1-Flash-1214`, port 8888.
- **Engine:** TensorFold native (Zig 0.17.0), BertholomusAI's `dsv41` family at TP=2, one rank on each Spark.
- **One command** on the first Spark: `./start.sh` sets up both Sparks and starts both ranks; `./stop.sh` stops them.
- **Optional:** a [systemd user service](docs/systemd.md) to supervise both ranks (you copy and enable it; the recipe installs nothing),
  and `ABLIT=1`, the matching [Keys overlay by drowzeys](docs/abliterated.md) (needs your Hugging Face token and gated access).

## Performance

### Current: DeepSeek-V4.1-Flash-1214 EXL3 v3 (2026-12-15)

Image `tensorfold-dsv41:exl3-tp2-8da86416bb79`, 1214 EXL3 v3 @ `8aa45ea4`, headless pair, `.env.example` config
(`CONTEXT=1048576`, `POOL=3276800`, `DISPLAY_KV_MIB=2032`, `PARALLEL=4`, spill 64 GiB, FP8 MoE and dense
projections on, `ENGRAM_AIO=0`, T25/T26/T27 off). Boot: **35.8 s**, model 105.05 GiB/Spark, `mixed pack: 13 float
linears`; KV caches **1,827 MiB on the display reserve + 957 MiB in normal memory**, pool **2,781 MiB a rank**
(replicated), arena **3,273 MiB** used; MemAvailable after load **8.8 GiB head / 9.1 GiB worker**; smoke and
`toolcheck` passed.

`tools/bench.py` (thinking off, temperature 0, random-word prompts, 3 reps, `cached=0`):

| Prefill, prompt tokens | 8K | 32K | 64K | 128K |
| --- | --- | --- | --- | --- |
| tok/s | 2,787.3 | 3,010.4 | 3,054.7 | 2,818.6 |
| TTFT | 2.76 s | 10.19 s | 20.08 s | 43.50 s |

| Decode / multi-stream (random-word prompt) | 1 | 2 | 4 |
| --- | --- | --- | --- |
| aggregate tok/s | 54.4 | 83.5 | 130.3 |
| per-stream tok/s | 54.4 | 42.6 | 33.9 |
| TTFT | 0.15 s | — | — |

The tables below are the earlier **1017 EAQ v1** pair baseline, kept for comparison.

Measured on one pair of **headless** Sparks (neither runs a desktop or GUI) with both GPUs capped at 2,200 MHz,
the configuration in [`.env.example`](.env.example) at the time of these runs: `CONTEXT=1048576`, `POOL=2236416`
(the shipped file now carries `3276800`), `PARALLEL=4`, `MAX_TOKENS=65536`, spill 64 GiB, FP8 MoE and dense
projections on, `TF_DS_T25_DRAFT_CAL=0`. Up to 4 streams, drafts on, real prose and code prompts, sparkDash's cells (5 reps each,
measured through the API from another machine):

| Decode, tok/s (aggregate, per stream, TTFT) | 1 stream | 2 streams | 3 streams | 4 streams |
| --- | --- | --- | --- | --- |
| Prose, temperature 0, thinking off, top_k 20 | 78.9 (TTFT 127 ms) | 107.7 total, 54.8 each (TTFT 232 ms) | 132.1 total, 45.4 each (TTFT 311 ms) | 152.7 total, 39.9 each (TTFT 391 ms) |
| Prose, temperature 0.7, thinking on, top_k 20 | 64.1 (TTFT 200 ms) | 96.8 total, 50.2 each (TTFT 329 ms) | 110.0 total, 39.1 each (TTFT 441 ms) | 123.9 total, 33.1 each (TTFT 551 ms) |
| Code, temperature 0, thinking off, top_k 20 | 113.3 (TTFT 193 ms) | 143.7 total, 73.7 each (TTFT 291 ms) | 163.9 total, 58.0 each (TTFT 396 ms) | 161.2 total, 44.1 each (TTFT 503 ms) |
| Code, temperature 0.7, thinking on, top_k 20 | 91.1 (TTFT 257 ms) | 115.1 total, 61.6 each (TTFT 385 ms) | 129.2 total, 47.0 each (TTFT 521 ms) | 134.1 total, 37.6 each (TTFT 655 ms) |

| Prefill, prompt tokens | 4K | 8K | 16K | 32K | 64K | 128K | 256K |
| --- | --- | --- | --- | --- | --- | --- | --- |
| tok/s | 2,862.4 | 3,054.1 | 3,076.5 | 3,138.6 | 3,135.3 | 2,837.4 | 2,705.1 |
| TTFT | 1.62 s | 2.87 s | 5.52 s | 10.63 s | 21.10 s | 46.39 s | 97.10 s |
| Prompt tokens counted | 4,117 | 8,212 | 16,407 | 32,789 | 65,557 | 131,095 | 262,163 |

**Latest numbers (2026-12-10, image `e67936a3ac59`, `POOL=3276800`, `ENGRAM_AIO=0`).** The same pair, the same
2,200 MHz cap; the decode cells are sparkDash's protocol (5 reps), the prefill cells are `tools/bench.py`
(3 reps, `cached=0` asserted — the sparkDash prefill re-run that day hit the prefix cache and is not quoted):

| Decode, tok/s (aggregate / per stream, TTFT) | 1 | 2 | 4 |
| --- | --- | --- | --- |
| Prose, temp 0, thinking off, top_k 20 | 78.5 (128 ms) | 109.4 / 54.7 (227 ms) | 160.0 / 40.0 (381 ms) |
| Code, temp 0, thinking off, top_k 20 | 113.2 (193 ms) | 147.8 / 73.9 (286 ms) | 174.0 / 43.5 (485 ms) |

| Prefill (`tools/bench.py`), prompt tokens | 8K | 32K | 64K | 128K |
| --- | --- | --- | --- | --- |
| tok/s | 2,918.7 | 3,154.1 | 3,160.6 | 2,915.4 |
| TTFT | 2.69 s | 9.96 s | 19.86 s | 43.07 s |

That day's one adopted change is `ENGRAM_AIO=0` (the paced reader pool): **+3.3 % cold prefill at 128K**
(44.57 s → 43.14 s, reproduced in both A/B orders; see the CHANGELOG 12-10 entry). Eleven kernel
investigations were run and recorded, none adopted: a fully implemented MMA sparse-attention kernel matched the
AOT on the window/sink/softmax path (`cos 1.000000`) but not on the compressed-KV FP4 layout and was ~5× slower
on `a_core`; the FP8 MMA ceiling is 209 TFLOPS (E4M3) and the sparse core is not MMA-bound; the indexer's `i_s`
is 9.4 % of the 128K pass and a 4-row batched kernel measured +0.1 %; a 96-row MoE tile is +2.3 % weight
traffic; the mHC mixes and Engram have no kernel-shaped lever (0 HMMA / 58 % pair exchange). The per-branch
results are in the CHANGELOG 12-10 entry.

**Headless pool sizing (updated 2026-12-07):** the shipped [`.env.example`](.env.example) now carries
`POOL=3276800` (800 × 4,096) and `DISPLAY_KV_MIB=2032` — values that are only meaningful with the **headless**
display reservation (a Spark that runs a desktop, or display KV off, wants the defaults). The larger pool keeps up to
three 884K-token turns resident instead of two: three such turns with 64K replies reserve 696 of the 800 chunks, and
two 884K plus one 478K turn reserve 595 — verified with three real concurrent requests (0 pool refusals, 0 snapshot
evictions, `MemAvailable` ≥ 8.16 GiB). The tables above were measured at `POOL=2236416`; the pool decides how many long
turns can be resident, not the per-token cost of a round.

These need **Engram's tables on local disk on both Sparks** (read over NFS, prefill falls to ~690-890 tok/s). The
previous official run (2,200 MHz, `CONTEXT=524288`, a head that also ran a desktop) is kept with a side-by-side delta
in [docs/measurements.md](docs/measurements.md#official-sparkdash-runs): prefill is **+31-47 %** and TTFT
**-24 to -32 %**; decode is within 4 % of it (prose t0 107.7 vs 110.6 at 2 streams, 152.7 vs 154.0 at 4). An earlier
pass of this same run, with `TF_DS_T25_DRAFT_CAL=0.05`, read 73.3 at 2 streams and 125.4 at 4 on prose t0 — that
switch collapsed multi-stream drafting, and `0` is why those cells now scale (`LOCAL.md` §3.38). The earlier GPU-clock
run, the `tools/bench.py` numbers on random-word prompts, the comparison with BertholomusAI's figures and the
479,012-token needle test are there too.

### Engine patches

The image carries the patch series in [`zig/patches/`](zig/patches/README.md). Each measured patch, its A/B
numbers, its gates and its rollback switch are in the [CHANGELOG](CHANGELOG.md); the live values are in
[`.env.example`](.env.example). The largest prefill gains on this pair are FP8 E4M3 routed-MoE (`0075`,
+19.5-22.0 % at 8K-128K) and FP8 E4M3 dense MLA projections (`0079`, +2.5-7.2 %); both are on and self-check
against the bf16 path on their first calls. Ladder checkpoints (`0074`) make a cancelled long prefill resume from
its last 64K rung. `0082-exl3-v3-plain-f16` (with `zig/patches-inputs/0003`) loads the 1214 EXL3 v3 pack's plain
F16/BF16 linears (compressor, indexer, sliced Engram `wkv`) and its renamed Markov-head tensors; old EXL3 packs
take the unchanged path.

## Requirements

- **Two DGX Sparks** (or two GB10 systems with 128 GB unified memory) with nothing else large on them: the weights take ~98 GiB a
  Spark, and `start.sh` refuses to start unless `MIN_AVAIL_GIB` (112) is available on each.
- **The same GPU clock ceiling on both** (`nvidia-smi -lgc 0,2200`): the ranks meet twice a layer, so the slower GPU sets the pace.
- **A direct ConnectX-7 link** (a QSFP cable, an IPv4 address on each end in one private subnet, a RoCE v2 GID); address both PCIe
  "twin" netdevs of the port on each Spark and both are used as rails.
- **Key-based ssh** from the head (which runs `./start.sh` and the API) to the worker; Docker with the NVIDIA runtime on both; `git`,
  `python3` and the `hf` CLI on the head.
- **Disk:** ~505 GB on the head plus ~25 GB for the image; ~310 GB on the worker plus the image.
- **NFS:** the worker mounts the head's Hugging Face cache read-only (or both Sparks run from a local copy).

The details, including the NFS setup and its troubleshooting, are in [docs/requirements.md](docs/requirements.md).

## Quick start

On the head:

```bash
git clone https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks.git
cd DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks
cp .env.example .env                             # the tested HEADLESS pair values; edit WORKER (API_KEY=1 in the example)
cp scripts/local.sh.example scripts/local.sh     # optional: the measured NCCL prefill bundle (WORKER may live here too)
DRY_RUN=1 ./start.sh                              # prints what it would do; changes and starts nothing
./start.sh
```

`WORKER` is the worker's ssh target. The ranks talk over the route to it: if it is on another network than the link, set
`FABRIC_PEER` to the worker's CX7 address. The worker needs no copy of this repository.

The first run sets up both Sparks ([what it does](docs/how-it-works.md)): the image on each (two Zig builds, ~6 minutes on a Spark), the checkpoint (~198 GiB)
and Engram's tables (~203 GB) downloaded on the head, the kit checked, both ranks' weight files written, Engram's tables
and rank 1's weight file on the worker's disk. Later starts load ~98 GiB of weights on each Spark. `start.sh` shows each
step and the server's log, runs a smoke test through both ranks, and prints `DeepSeek-V4.1-Flash-1214 is now LIVE!
on port 8888` with the endpoint.

Any OpenAI client works with `base_url = "http://<head-address>:8888/v1"` and the model `DeepSeek-V4.1-Flash-1214`.
The model thinks before it answers unless a request turns thinking off, so give replies enough `max_tokens`.

```bash
./start.sh restart                                       # restart both ranks, e.g. after changing a setting
./stop.sh                                                # stop both ranks and free their GPU memory
docker logs -f dsv41-1017-exl3-tf                        # rank 0's log (here)
ssh <worker> docker logs -f dsv41-1017-exl3-tf           # rank 1's log (why it exited, if it did)
python3 tools/validate.py http://<head-address>:8888 --model DeepSeek-V4.1-Flash-1214   # text, thinking, tools, image, long prompt
API_URL=http://<head-address>:8888 python3 tools/toolcheck.py    # also needle.py (a passphrase in ~195k tokens), end_of_turn.py
```

## Switching between the two supported models

The recipe serves the **new 1214 EXL3 v3** pack by default and also supports the **earlier 1017 EAQ v1** pack.
You switch with one setting in `.env` (or `MODEL_ID` in the environment / `scripts/local.sh`):

| Model | `.env` line | Checkpoint | Engram tables |
| --- | --- | --- | --- |
| **1214 EXL3 v3 (default)** | leave `MODEL_ID` unset/commented | `Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw` @ `8aa45ea4` | `deepseek-ai/DeepSeek-V4.1-Flash-1214` @ `1589ebaa` |
| **1017 EAQ v1** | `MODEL_ID=Mia-AiLab/DeepSeek-V4.1-Flash-1017-EXL3-EAQ-v1-2.9-bpw` | `Mia-AiLab/DeepSeek-V4.1-Flash-1017-EXL3-EAQ-v1-2.9-bpw` @ `45ee5d0f` | `deepseek-ai/DeepSeek-V4.1-Flash-1017` @ `1bae0e10` |

To serve the earlier 1017 EAQ v1 model instead, add this line to `.env`:

```bash
MODEL_ID=Mia-AiLab/DeepSeek-V4.1-Flash-1017-EXL3-EAQ-v1-2.9-bpw
```

Its revision and the matching 1017 Engram are derived automatically from `MODEL_ID`. To switch back to the 1214
default, remove or comment out that line. Then run `./start.sh restart` (use `./scripts/prepare.sh` first if the selected
model's files are not cached yet; each model keeps its own revision-keyed cache/rank-cache/Engram folders, so switching
back does not re-download the other one). EAQ v1.1 is not supported. The two packs have different weights, so don't
compare their outputs bit-for-bit.

## Main settings

Settings come from the environment, `scripts/local.sh` or `.env`; every setting and its default is in
[`scripts/config.sh`](scripts/config.sh), and [docs/configuration.md](docs/configuration.md) explains them. The ones you are likely to touch:

| Setting | Default | |
| --- | --- | --- |
| `WORKER`, `FABRIC_PEER` | | the worker's ssh target, and its CX7 address if it is on another network than the link |
| `CONTEXT` | 1048576 | the most positions one request may use; on a head that carries other software, 524288 is the practical limit ([memory](docs/memory-and-safety.md)) |
| `PARALLEL` | 4 | requests at once (the family was measured at 4) |
| `THINKING`, `REASONING_EFFORT` | 1, empty | think first unless a request turns it off; the default effort |
| `DRAFTS` | 1 | the checkpoint's DSpark draft blocks (drafted replies equal plain ones) |
| `MODEL_ID` | `Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw` | model selector; set `Mia-AiLab/DeepSeek-V4.1-Flash-1017-EXL3-EAQ-v1-2.9-bpw` for the earlier 1017 EAQ v1 pack — see [Switching between the two supported models](#switching-between-the-two-supported-models) |
| `ABLIT` | 0 | `1` applies the Keys overlay ([abliterated mode](docs/abliterated.md)) |
| `API_KEY` | 0 | `1` makes rank 0 require a key; the API is open on the network by default |
| `HOST`, `PORT`, `SERVED_NAME` | 0.0.0.0, 8888, `DeepSeek-V4.1-Flash-1214` | |
| `MIN_AVAIL_GIB`, `MEMGUARD_GIB` | 112, 2.5 | the memory `start.sh` demands, and the floor under which `scripts/memguard.sh` kills a rank |
| `SPILL_GIB`, `KV_SHARD`, `POOL` | 0 (off), 0 (off), empty | [spill v2 and KV sharding](docs/spill-and-kv-sharding.md) |
| `DISPLAY_KV_MIB` | 0 (off) | **headless only** (`0039`): MiB of the GB10's display reservation to put the KV caches on (whole 16 MiB steps up to 2032); the shipped example uses `2032` with `POOL=3276800` (1,827 MiB on the reserve, 957 MiB in normal memory). A Spark running a desktop, or display KV off, leaves it 0 |

Extra arguments to `./start.sh` go to rank 0's `tensorfold-native serve` after the defaults; every `TENSORFOLD_*`, `TF_DS_*`,
`TF_FILL_*` and `TF_SPILL_*` variable you set goes to both ranks.
`TENSORFOLD_TOOL_STREAM=hold` makes a stream with tools send its tool calls whole when the reply ends instead of as they
decode (`live`, the default; `zig/patches/README.md`, `0065`).

## Documentation

- [Requirements](docs/requirements.md): hardware, link, ssh, disk, NFS and what gets downloaded
- [How `start.sh` and `prepare.sh` work](docs/how-it-works.md)
- [Configuration](docs/configuration.md): every setting, and the log settings
- [Memory and safety](docs/memory-and-safety.md): `CONTEXT` and `POOL`, admission, `memguard`, the head's headroom
- [Spill v2 and KV sharding](docs/spill-and-kv-sharding.md) (ported, off by default) and [the port's settings](docs/PORT-RECIPE.md)
- [Abliterated mode](docs/abliterated.md)
- [Status and measurements](docs/measurements.md): what was checked, the official benchmarks and their history
- [The engine](docs/zig-engine.md), [systemd](docs/systemd.md), [Hermes Agent](docs/hermes-agent.md), [fork deploys](docs/FORK-DEPLOY.md)
- [Engine patches](zig/patches/README.md), [CHANGELOG](CHANGELOG.md), [CREDITS](CREDITS.md)

## Repository layout

```
start.sh, stop.sh            start and stop both ranks
scripts/config.sh            every setting and its default (layered: environment, scripts/local.sh, .env)
scripts/nodes.sh             the worker over ssh, the CX7 link and its RoCE rails, NFS volume, NCCL settings
scripts/prepare.sh           image, downloads, kit, token map, weight files, the worker's NFS volume and disk
scripts/memguard.sh          the memory watchdog start.sh runs on both Sparks (kills a rank's container below MEMGUARD_GIB)
scripts/zig_flags.py         start.sh's check of rank 0's serve flags against the image's `capabilities --json`
scripts/port.sh              the ported features' settings (spill v2, KV sharding, POOL), checks and engine mapping
scripts/port_test.sh         checks of scripts/port.sh (no Sparks needed)
scripts/port-patches.sh      exports engine work after the port's series as zig/patches/0024-..., checked on a clean TF_REF
scripts/publish-image.sh     pushes the built image to ghcr.io (only on purpose)
zig/Dockerfile, zig/patches  the engine image; patches to the pinned engine (see `zig/patches/README.md`)
model/chat_template.jinja    the chat template rank 0 serves
tools/validate.py            an end-to-end check of a running server
tools/bench.py               prefill, decode, multi-stream and needle measurements as JSON, with `--compare A.json B.json`
tools/exact.py               records a server's replies (token hashes) on a fixed prompt set and compares two records: proves a new image equals the old one
tools/smoke.py               a quick correctness check: health, stop strings, streaming, a tool call and its result
tools/prompt_reuse.py        a conversation resumes from its kept prompt state (from the GLM-5.3-Flash recipe)
tools/toolcheck.py, needle.py, end_of_turn.py, anthropiccheck.py   single checks, from the GLM-5.3-Flash recipe
tools/claims/                checks of a patch's promise against a running server
docs/zig-engine.md           how the pieces fit, and what is not verified
docs/measurements.md       what was checked and measured on a pair of Sparks
docs/requirements.md, how-it-works.md, configuration.md, memory-and-safety.md, abliterated.md, spill-and-kv-sharding.md
                             the recipe's setup, settings and safety notes, one page each
docs/PORT-RECIPE.md          the GLM port's settings, their engine mapping, deploy and rollback
docs/FORK-DEPLOY.md          updating and rolling back the port fork that serves on gx10-a
docs/hermes-agent.md         Hermes Agent as a client (by Steve Darlow)
```

## License

This recipe's own code, scripts and documentation: Apache-2.0 ([`LICENSE`](LICENSE), [`NOTICE`](NOTICE)). The weights keep
their own MIT license (DeepSeek's; Mia's AI Lab's quantization). TensorFold, BertholomusAI's fork and kit, and the other
third-party parts keep theirs ([`NOTICE`](NOTICE)).

## Credits

- **[DeepSeek](https://huggingface.co/deepseek-ai)**: DeepSeek-V4.1-Flash-1214, its weights, its DSpark draft blocks, its
  Engram tables and its reference inference code (MIT).
- **Mia's AI Lab** ([Mia-AiLab](https://huggingface.co/Mia-AiLab)): the 1214 EXL3 v3 2.9 bpw quantization served by default,
  [`Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw`](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw)
  (MIT), the earlier 1017 EAQ v1 pack
  [`Mia-AiLab/DeepSeek-V4.1-Flash-1017-EXL3-EAQ-v1-2.9-bpw`](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1017-EXL3-EAQ-v1-2.9-bpw)
  (selectable with `MODEL_ID`), the earlier 1017 release
  [`Mia-AiLab/DeepSeek-V4.1-Flash-EXL3-2.9bpw`](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-EXL3-2.9bpw) whose
  per-tensor widths they equal, and the official 1214 chat template (`model/chat_template.jinja`).
- **[turboderp](https://github.com/turboderp-org)**: [ExLlamaV3](https://github.com/turboderp-org/exllamav3), the EXL3 format
  and its quantizer (MIT).
- **[drowzeys](https://huggingface.co/drowzeys)**: authored the optional [Keys abliteration overlay and Mia EAQ 2.9 bpw
  application script](https://huggingface.co/drowzeys/keys-DeepSeek-V4.1-Flash-1017-Abliterated/tree/0bdc2036113c4fdda38ef6005b3cbc0bc0dfa0f0)
  used by `ABLIT=1` (MIT).
- **[TensorFold](https://github.com/ashhart/TensorFold)** by Ash Hart ([ashhart](https://github.com/ashhart)) and the
  TensorFold contributors (Apache-2.0): the native Zig engine and its OpenAI-compatible server.
- **[BertholomusAI (Albert Lee, @bertholomus)](https://github.com/bertholomus)** (Apache-2.0): the DeepSeek-V4.1-Flash
  family on TensorFold's native engine (the two-node tensor-parallel split, the EXL3 kernels' use, Engram, DSpark drafting,
  the RDMA ring, the vision tower), in their fork
  [bertholomus/TensorFold, branch `deepseek-v41-zig`](https://github.com/bertholomus/TensorFold/tree/deepseek-v41-zig) at
  [`fbbc971`](https://github.com/bertholomus/TensorFold/commit/fbbc97132cd004237d9887b8d3185896efaedc5c) (the pin of pull request #77), and its
  weight-file and token-map tools, in their branch
  [`deepseek-v41-zig-tp4`](https://github.com/bertholomus/TensorFold/tree/deepseek-v41-zig-tp4) at
  [`5940208`](https://github.com/bertholomus/TensorFold/commit/59402086381a42c74d53053443224eec2790b4c5); the kernel kit,
  the served settings and the two-node launch commands, in their recipe
  [bertholomus/deepseek-v4.1-tensorfold-tp2-2xgb10](https://github.com/bertholomus/deepseek-v4.1-tensorfold-tp2-2xgb10) at
  [`abe07c7`](https://github.com/bertholomus/deepseek-v4.1-tensorfold-tp2-2xgb10/commit/abe07c7d509a0199cc7fec15263be2aa52ac652f).
  Commits in that branch by [sayyidfareed](https://github.com/sayyidfareed) (RDMA GID and MTU),
  [Lucas Peters](https://github.com/lucas-peters) (indexer alignment; the kit's `_topk_sel` variant), lepetitprince716-prog
  (expert-run loading), LeetJoe (image placeholder escaping) and Manrique ([hashd1ve](https://github.com/hashd1ve)) (kept-state fixes,
  the prompt pass in pieces, image prompt states, DSML tag reading).
- **[Coinupbtc](https://github.com/Coinupbtc)** (@Coinupbtc) authored `zig/patches/0005-prefill-interleave.patch`, in
  [pull request #5](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/5) (commit [`27e02c6`](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/5/commits/27e02c605eae0997ed9161baaf583dd3ad431bb3)): decode rounds and cancels for the other live streams between the chunks of a long prompt pass.
- **Hector Isaza** ([hecisaza](https://github.com/hecisaza)) authored `zig/patches/0035-engram-lead-failure-paths.patch`, in
  [pull request #79](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/79) (commit
  [`549f473`](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/79/commits/549f473d4a5fd2ba39dc6eb666255a18bece098e)):
  an Engram prompt read that fails on one rank ends the pair instead of hanging it, a table shorter than the hasher's row range is
  refused at start, and the Engram readers and the AIO, `Model.open`, `Pool.init` and `Tables.open` failure paths release what they made.
  Hector Isaza also wrote `tools/claims/0046-server-get-delete-body-discard.sh`, with the verify step of [inference-agent-kit](https://github.com/hecisaza/inference-agent-kit).
  He also authored `zig/patches/0064-dsml-opener-short-payload.patch`, the parser guard first written as `0053` of the
  4-Spark recipe ([pull request #50](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1017-4x-DGX-Sparks-TensorFold/pull/50)),
  and `zig/patches/0065-dsml-value-holds-closer.patch`, the DSML value fix first written as `0052` there
  ([pull request #49](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1017-4x-DGX-Sparks-TensorFold/pull/49)).
- **Lukasz Raczylo** ([lukaszraczylo](https://github.com/lukaszraczylo)) authored `zig/patches/0049-first-draft-depth.patch` (a stream's first drafts after its prompt take the head's depth), in [pull request #104](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/104).
- **Lukasz Raczylo** ([lukaszraczylo](https://github.com/lukaszraczylo)) authored `zig/patches/0050-draft-calibration.patch` (`TF_DS_T25_DRAFT_CAL`, the per-stream draft calibration), in [pull request #105](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/105).
- **Lukasz Raczylo** ([lukaszraczylo](https://github.com/lukaszraczylo)) authored `zig/patches/0051-prompt-rows.patch` (`TF_DS_PROMPT_WINDOW_ROWS` and `TF_DS_PROMPT_GEMM_ROWS`), in [pull request #106](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/106).
- **Christopher A. Williamson** ([cawilliamson](https://github.com/cawilliamson)) authored `zig/patches/0046-server-get-delete-body-discard.patch`, in
  [pull request #37](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1017-4x-DGX-Sparks-TensorFold/pull/37) of the 4-Spark recipe (commit
  [`0430154`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1017-4x-DGX-Sparks-TensorFold/pull/37/commits/0430154e85ed00702a76989f7ba83282eb3eefd8)):
  a `GET` or `DELETE` body is read and dropped before its route, so a kept connection cannot hand those bytes to the next request.
- **[shalk3](https://github.com/shalk3)** authored `zig/patches/0066-load-prefetch.patch` (`TF_DS_LOAD_PREFETCH`, the rank cache read
  ahead of the weight loader), first as `0046` of the 4-Spark recipe in
  [pull request #20](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1017-4x-DGX-Sparks-TensorFold/pull/20) (commit
  [`bf514ca`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1017-4x-DGX-Sparks-TensorFold/pull/20/commits/bf514caf66de2843baaa8b4fc7af18957ffb1bfb));
  ported to this engine by Hector Isaza.
- **[SvangenStudios](https://github.com/SvangenStudios)** authored `zig/patches/0067-orphan-dsml-closer-diagnostic.patch` (a diagnostic for
  replies made only of orphan DSML closing tags), first as `0043` of the 4-Spark recipe in
  [pull request #32](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1017-4x-DGX-Sparks-TensorFold/pull/32); ported to this engine by Hector Isaza.
- **[making](https://github.com/making)** measured the CPU temperature with the RDMA proxies pinned to Cortex-A725 cores, in
  [issue #40](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1017-4x-DGX-Sparks-TensorFold/issues/40) of the 4-Spark recipe;
  `zig/patches/0068-rdma-proxy-cpus.patch` ports that recipe's `TF_DS_RDMA_CPUS` (its `0001`, by Mia's AI Lab) to this engine, by Hector Isaza.
- **eleata** ([eleata](https://github.com/eleata)) authored the engine pin `fbbc971` and the rebase of the patch series onto it, in [#77](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/77).
- **Maciej Kowalik** ([koniaik](https://github.com/koniaik)) authored `zig/patches/0029` to `0032` (the Anthropic frontend's thinking
  budget, `clear_thinking`, mid-conversation `system` and the stream keep-alive ping), in [#53](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/53), [#71](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/71), [#72](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/72) and [#76](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/76).
- **E-Zou Shen** ([ezoushen](https://github.com/ezoushen)) authored `zig/patches/0033-graph-cap.patch` (`GRAPH_CAP`), in [#70](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/70).
- **Coinupbtc** also authored `zig/patches/0027` (the text before a reply's tool calls) and `0028` (a request's own text never becomes a
  control token), in [#44](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/44) and [#43](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/43).
- **Qingchen Yu** ([markyu0401](https://github.com/markyu0401)) authored the check that the ranks' Engram folders match before a stop, in [#64](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/64).
- **Mykhailo Tamarin** ([MykhailoTamarin](https://github.com/MykhailoTamarin)) authored the mixed-pack loader patches (originally for EAQ v1.1), in [#57](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/57).
- **Robert Wojciechowski** ([wojo](https://github.com/wojo)) authored the GLM-5.3-Flash recipe's spill tier and KV sharding that
  `zig/patches/0011` to `0022` port, the port's scripts, and `zig/patches/0023` (also his [#40](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/40)); **[BadAd84](https://github.com/BadAd84)**
  authored the spill block tier's design and checks there.
- **aaa4xu** ([aaa4xu](https://github.com/aaa4xu)) authored the indexer split's default from token 131,072, in [#35](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/35);
  **aoeu10** ([aoeu10](https://github.com/aoeu10)) the worker file-view check, in [#25](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/25); **Matthew Vandergrift**
  ([mvandergrift](https://github.com/mvandergrift)) the worker cache cleanup without bare globs, in [#19](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/19);
  **yume-arasaki** ([yume-arasaki](https://github.com/yume-arasaki)) `tools/bench.py`'s port default, in [#39](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/39);
  **sunlinhua-dotcom** ([sunlinhua-dotcom](https://github.com/sunlinhua-dotcom)) the `ABLIT=1` stock-dtype fix, in [#12](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/12).
- **[SvangenStudios](https://github.com/SvangenStudios)** authored `stop.sh`'s exit status, the prepared marker and `scripts/test_scripts.py`, and
  `tools/validate.py`'s checks and tests, in pull requests [#4](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1017-4x-DGX-Sparks-TensorFold/pull/4) and [#5](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1017-4x-DGX-Sparks-TensorFold/pull/5) of the 4-Spark recipe;
  **[manuel1618](https://github.com/manuel1618)** the cached prompt-token counter in `/metrics`, in [#8](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1017-4x-DGX-Sparks-TensorFold/pull/8) there, a backport of
  the TensorFold commit `ce0d9053` by **[juliankang4](https://github.com/juliankang4)**; **[shanedertrain](https://github.com/shanedertrain)**
  diagnosed the early-rendezvous problem in [that recipe's issue #3](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1017-4x-DGX-Sparks-TensorFold/issues/3).
- **Mia's AI Lab**: this recipe's scripts, adapted from
  [GLM-5.3-Flash-EXL3-2x-DGX-Sparks-TensorFold](https://github.com/MiaAI-Lab/GLM-5.3-Flash-EXL3-2x-DGX-Sparks-TensorFold)
  (branch `zig-engine`), with code by webzone (both PCIe links of a port as twin rails), [Alexbob0](https://github.com/Alexbob0)
  (workers by host name; `tools/end_of_turn.py`) and john (each rank's rendezvous address); `tools/anthropiccheck.py` by
  Eduardo Florencio ([eduffd](https://github.com/eduffd)), and the Hermes Agent page by Steve Darlow
  ([@kerpopule](https://github.com/kerpopule)).
- **hashd1ve** ([hashd1ve](https://github.com/hashd1ve)): the change to `model/chat_template.jinja` that writes each piece of the
  prompt out as it is made instead of adding it to one growing string, which cut rank 0's memory growth with long
  conversations ([issue #1](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/issues/1)).
- **Mia's AI Lab**: this recipe's own engine patches, `zig/patches/0001` (a change to BertholomusAI's engine, written
  for this recipe, Apache-2.0: the prefill indexer split between the two ranks); `0002` (a second AIO ring for Engram reads) and
  `0006` (image prompt states) were retired when the pin moved to `fbbc971`, and a prompt-cache placement patch before them when the
  pin moved to `629c524`; `0037` and `0038` (the early rendezvous port; the 16-byte aligned index views); also `tools/exact.py` (token-hash replay check) and `scripts/memguard.sh`.
  The idea of splitting the indexer is drowzeys's, from the GLM-5.3-Flash recipe's design (no code of it was used).
  `0004` (`tool_choice` enforcement) is Mia's AI Lab's Zig call gate from its Flash Next CUDA engine, carried into the
  DeepSeek-V4.1 lanes; that gate is a port of the call gate in TensorFold's Python engine (`call_gate.py`), by the
  TensorFold contributors (Apache-2.0).
- **NVIDIA**: the DGX Spark and GB10 hardware, and the PyTorch container (`nvcr.io/nvidia/pytorch:26.07-py3`) the image is
  built on (CUDA, NCCL, cuBLAS; under NVIDIA's container license).

Full list, with commits: [`CREDITS.md`](CREDITS.md).
