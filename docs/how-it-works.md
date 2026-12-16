# What `start.sh` and `scripts/prepare.sh` do



`scripts/prepare.sh` (run by `start.sh` when something is missing; safe to re-run) on the head:

1. checks docker, the GPU, ssh and the link;
2. builds the image from `zig/Dockerfile` (the pinned engine, the inputs' tools and the upstream Engram packer) and copies
   it to the worker;
3. downloads the checkpoint and Engram's two shards (with their index and config) at their pinned revisions, and checks the
   shards' sizes (`VERIFY_SHA=1` also their sha256, as the model card lists them: the 1214/1017 tables are checked
   against their release);
4. fetches the kit at `KIT_REF`, makes its four RoPE tables and the image routing bias from the checkpoint, and checks every
   file against the kit's MANIFEST (the image bias may differ: it is made from the served checkpoint);
5. writes Engram's token map and rank 0's weight file from the checkpoint (no GPU), packs rank 0's Engram row shards
   (`ENGRAM_PACKED=1`, ~94 GiB in `HEAD_ENGRAM_DIR`, verified against the release), and writes the folder rank 0 serves
   (the checkpoint's files linked, with `model/chat_template.jinja`: the release ships its chat format as
   `encoding/encoding.py`, which the server cannot run);
6. creates the worker's NFS volume and checks it;
7. with `ENGRAM_PACKED=1` packs rank 1's Engram row shards on the worker (~94 GiB, read from the NFS volume, verified
   against the release); with `ENGRAM_PACKED=0` copies the full Engram tables to the worker's disk. Then writes rank 1's
   weight file there from the checkpoint over NFS.

`start.sh` then starts rank 1 on the worker (`tf-dsv41-lanes`, following) and rank 0 here (`tensorfold-native serve`), waits
for the API, and runs a smoke test.
