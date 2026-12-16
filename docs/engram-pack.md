# Engram packing (`ENGRAM_PACKED=1`)

The branch `develop-1214-engramm` adds the Engram repack from the upstream recipe (`develop`):

- `scripts/prepare.sh` runs `tf-dsv41-engram-pack` (upstream `ashhart/TensorFold` @ `83b5b7f`, built into the image from
  `ENGRAM_PACK_REF`) on the two base-model Engram shards (47 and 48).
- Each rank gets its own packed row shards, `engram-l1-r0of2.bin`, `engram-l14-r0of2.bin` on the head and
  `engram-l1-r1of2.bin`, `engram-l14-r1of2.bin` on the worker, plus `engram-manifest.json`.
- A packed shard is a 4 KiB header followed by 264-byte rows: 256 E4M3 values and 8 E8M0 scales. It holds only the rows
  that rank's hash columns can produce (~half the table).
- `zig/patches/0083-engram-packed-shards.patch` teaches our serving engine to read them: one 264-byte read per row
  instead of a weight read plus a scale read, and the rank's span is checked at start.
- The bytes are the same FP8 values as the release; no quantization or reply bits change. `ENGRAM_PACKED=0` keeps the
  original safetensors path unchanged.

## Disk footprint

| Item | Before (`ENGRAM_PACKED=0`) | After (`ENGRAM_PACKED=1`) |
| --- | --- | --- |
| Head source Engram shards in `HF_CACHE` | ~203 GB | ~203 GB (kept for packing/verification) |
| Head rank 0 Engram folder | 0 (HF snapshot used) | ~94 GiB (`HEAD_ENGRAM_DIR`) |
| Worker Engram folder | ~203 GB full copy | ~94 GiB (`WORKER_ENGRAM_DIR`) |
| Worker rank 1 weight file | ~106 GB | ~106 GB |

So the worker saves ~109 GB after the old full copy is removed; the head adds ~94 GiB while the full source stays in
`HF_CACHE`. If you delete the head's `HF_CACHE` Engram snapshot you save ~203 GB there too, but a later `prepare.sh` has
to download it again.

## How to run

On the head, in the repository:

```bash
git fetch origin develop-1214-engramm
git checkout develop-1214-engramm

# optional: inspect the commands and preflight without stopping anything
DRY_RUN=1 ./start.sh

# prepare (builds the image with the packer, packs both ranks, verifies the shards) and start
./start.sh restart
```

`./start.sh` runs `scripts/prepare.sh` automatically because the image hash and prepared marker changed. The first run
with packed Engram does:

1. builds the image with `tf-dsv41-engram-pack` (engine + inputs tools + packer, ~6 min);
2. packs rank 0's shards into `HEAD_ENGRAM_DIR` (default
   `~/.cache/dsv41-tensorfold/engram-1589ebaa-r0`) and verifies them against the release;
3. packs rank 1's shards on the worker into `WORKER_ENGRAM_DIR` (default
   `~/.cache/dsv41-tensorfold/engram-1589ebaa-r1` on the worker) over NFS and verifies them;
4. starts both ranks with `TF_DS_ENGRAM_PACKED=1`.

The full Engram shards are still downloaded/checked on the head in `HF_CACHE`; they are the source for packing and
verification.

### Run preparation only

```bash
./scripts/prepare.sh
# then
./start.sh
```

### What success looks like

`scripts/prepare.sh` logs:

```text
[prepare.sh] Packing rank 0 Engram shards into .../engram-1589ebaa-r0 (~94 GiB)
[prepare.sh] Rank 0's packed Engram shards verified against the release
[prepare.sh] Worker: packing rank 1 Engram shards on ... (~94 GiB, read from the NFS volume)
[prepare.sh] Rank 1's packed Engram shards verified against the release on ...
```

On start, each rank logs:

```text
info: dsv41: Engram tables: /engram (packed per-rank shards)
```

and the smoke test still prints `OK: ...`.

### Disk space

Before packing, `prepare.sh` refuses if:

- the head's `HEAD_ENGRAM_DIR` filesystem has less than ~100 GiB free (rank 0 pack is ~94 GiB);
- the worker's `WORKER_ENGRAM_DIR` filesystem has less than ~100 GiB free plus ~130 GiB if rank 1's weight file is not
  already there.

If your worker is tight on space and still has the old full Engram copy (~203 GB), you can remove it **after** the packed
server has started successfully:

```bash
# check the path first (default for 1214; use the revision for another model)
ssh "$WORKER" 'ls -ld ~/.cache/dsv41-tensorfold/engram-1589ebaa'
ssh "$WORKER" 'rm -rf ~/.cache/dsv41-tensorfold/engram-1589ebaa'
```

Keep the head's `HF_CACHE` Engram shards: they are the packing source and what `prepare.sh` verifies against.

## Verify manually

The packer and the engine have their own checks:

```bash
# inside the image, on the head (rank 0)
docker run --rm --network none -v "$HOME/.cache/huggingface:/hf:ro" \
  -v "$HOME/.cache/dsv41-tensorfold/engram-1589ebaa-r0:/engram:ro" \
  --entrypoint tf-dsv41-engram-check \
  tensorfold-dsv41:exl3-tp2-<hash> /engram --packed 1 --rank 0 --world 2 --rows 256

# on the worker (rank 1), or with --engram-packed 1 / TF_DS_ENGRAM_PACKED=1
ssh "$WORKER" 'docker run --rm --network none --entrypoint tf-dsv41-engram-check \
  -v "$HOME/.cache/dsv41-tensorfold/engram-1589ebaa-r1:/engram:ro" \
  tensorfold-dsv41:exl3-tp2-<hash> /engram --packed 1 --rank 1 --world 2 --rows 256'
```

`tf-dsv41-engram-check` reports buffered pool, O_DIRECT pool and Linux AIO reads for every layer; all three must be
equal. The packer's `verify` command (used by `prepare.sh`) checks sampled rows against the original release shards.

## Switching back (`ENGRAM_PACKED=0`)

To use the original safetensors tables without reverting the branch:

```bash
ENGRAM_PACKED=0 ./start.sh restart
```

The prepared marker includes `ENGRAM_PACKED`, so `start.sh` runs `prepare.sh` with `ENGRAM_PACKED=0` and the old paths:

- rank 0 reads the HF snapshot (`HEAD_ENGRAM_DIR` empty);
- rank 1 uses `WORKER_ENGRAM_DIR=.../engram-1589ebaa` (the full copy). If you deleted that full copy, `prepare.sh` copies
  it again (~203 GB over NFS); it needs the worker disk space for it.

To switch back to packed later:

```bash
ENGRAM_PACKED=1 ./start.sh restart
```

## Settings added

| Setting | Default | Meaning |
| --- | --- | --- |
| `ENGRAM_PACKED` | `1` | `1`: pack and read per-rank row shards; `0`: original safetensors tables |
| `ENGRAM_PACK_LAYERS` | `1,14` | Engram layer ids packed and checked |
| `ENGRAM_PACK_REPO` | `https://github.com/ashhart/TensorFold.git` | upstream repository for the packer |
| `ENGRAM_PACK_REF` | `83b5b7f186570f74066f31454b43f499d54a8628` | pinned packer commit (part of the image hash) |
| `HEAD_ENGRAM_DIR` | `~/.cache/dsv41-tensorfold/engram-<rev>-r0` with packed | rank 0's Engram folder (mounted at `/engram`) |
| `WORKER_ENGRAM_DIR` | `$HOME/.cache/dsv41-tensorfold/engram-<rev>-r1` with packed | rank 1's Engram folder (mounted at `/engram`) |

The spill-tier rank fingerprint compares the packed layout by layer/total rows/row bytes, not the per-rank shard names
or sizes; `start.sh`'s `port_engram_check` checks the same layout before anything is stopped.

## Performance notes and A/B

Packing changes I/O, not math:

- one 264-byte read per row instead of two reads (weight tensor + scale tensor);
- each Spark reads only its rank's row span from a ~94 GiB file instead of the full ~203 GB tables.

Our current recipe default is `ENGRAM_AIO=0` (the paced reader pool). To compare:

```bash
# baseline (full tables, old path)
ENGRAM_PACKED=0 ./start.sh restart
# run your prefill/decode benchmark (tools/bench.py, tools/prompt_reuse.py, ...)

# packed path
ENGRAM_PACKED=1 ./start.sh restart
# run the same benchmark
```

Expect a small effect at best: in the recorded profile, Engram is ~15 % of a 128K prefill pass and ~58 % of that is the
inter-Spark exchange, not disk. The main guaranteed win is disk: ~94 GiB instead of ~203 GB on the worker, and one
read per row instead of two. Replies must be identical (`tools/exact.py`).

## Troubleshooting

- **`MissingEngramTable` / `BadEngramShard`**: a packed shard is missing, truncated or has a header for another rank.
  Run `./scripts/prepare.sh` again (it removes partial `engram-l*-r*of2.bin` and `.part` files and repacks).
- **`BadEngramTable` in `EngramHost.init`**: a shard's row span does not match this rank's hash columns (e.g. a rank 0
  shard placed in rank 1's folder, or a different `ENGRAM_PACK_LAYERS`). Rerun `./scripts/prepare.sh`.
- **Fingerprint mismatch with spill on**: `port_engram_check` reports different packed layouts; check both
  `HEAD_ENGRAM_DIR` and `WORKER_ENGRAM_DIR` hold shards packed for the same release/layers, then rerun prepare.
- **`ENGRAM_PACKED=1` on a machine without the packed files**: `start.sh` refuses before stopping anything; run
  `./scripts/prepare.sh` or use `ENGRAM_PACKED=0`.
