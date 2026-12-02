# perf TODO — branches and Spark validation

Updated: 2026-12-02 after round 2. No Spark benchmarks were run from the Pi.

`exact.py` on this kit is **44/44** (36 prompt + 8 concurrent/solo), not 36.

## Round 1

| Branch | Verdict | Evidence |
|---|---|---|
| `perf/nccl-env` | **KEEP candidate**: +1.3–1.5% prefill, decode unchanged | `runs/perf/` |
| `perf/decode-k5-32rows` | **REJECT**: C4 structured −54.9%; 24-row split had no native variant, acceptance collapsed | `runs/perf/` |
| `perf/prefill-pass-8192` | **REJECT as tested**: `TooManyRows` on every pass >4,096 rows | `runs/perf/` |

## Round 2

| Branch | Verdict | Evidence |
|---|---|---|
| `perf/nccl-env-adopt` | **KEEP (confirmed)**: +1.5–1.7% prefill at 8K–128K, decode/TTFT flat, exact 44/44, no NCCL/memguard/stall/pair-broken event. **Live on the pair.** | `runs/perf/nccl-env-adopt/` |
| `perf/prefill-pass-8192-v2` | **REJECT as a default**: 8,192 passes run after `0076`, but warm gain is only ~+1% (8K −0.2%, 32K +0.4…+1.3%, 64K +0.9…+1.8%, 128K +0.8…+2.2%); arena 3,053→5,486 MiB, scratch 1,913→3,826 MiB, ~2.2 GiB less headroom; first boot after rebuild 64K −24%, 128K −13% (cold Engram cache). 4,096 control matches develop. | `runs/perf/prefill-pass-8192-v2/` |
| `perf/decode-kit-32rows` | **BLOCKED**: `build_kit.sh` step 6 → `aot_extra.py` → `ModuleNotFoundError: tensorfold`; `TF_REF` (`deepseek-v41-zig`, `fbbc971`) has 0 Python files, the image has no `tensorfold`, the kit repo has no Python tree. The tree exists only on `deepseek-v41-tp2`, which does not contain `fbbc971`. Kit audit: 53 row-dependent launches 1..32, 18 missing; the 24/32-row gates would still split 16+8. | `runs/perf/decode-kit-32rows/` (`build-kit.log`, `kit-audit.txt`) |

## Current live state

- Serve: `perf/nccl-env-adopt` + NCCL bundle, image `9a3a1f100bf5`, spill 64 "the ranks agreed", 10.0/11.3 GiB, `/health` ok, smoke DEPLOYMENT OK, both containers Up.
- Kit untouched; published `MANIFEST` sha256 `8c6dcb71…`, backup at `~/.cache/dsv41-tensorfold/kit-abe07c7d-orig`.
- `.env` only `API_KEY=0`; `LOCAL.md` updated, nothing committed; no checkpoints/caches/images/worktrees deleted; v2 image `6655aad042b4` and v1 `f926bb8adc8e` left in place.

## Decisions / next actions

- [x] Merged `perf/nccl-env-adopt` into `develop` at `c3af0ab` (`perf: adopt measured NCCL prefill bundle (+1.5-1.7%)`); pushed.
- [x] Record round 2 verdicts in the branch docs and TODO.
- [ ] Do **not** merge `perf/prefill-pass-8192-v2`; keep as evidence. The cold-boot cliff and ~2.2 GiB headroom loss outweigh ~+1% warm gain.
- [ ] Native 24/32-row kit is **blocked**, not a performance reject. Only unblock if C4 structured is a priority:
  - point `build_kit.sh` step 6 at a `deepseek-v41-tp2` checkout at a commit matching `KIT_REF abe07c7`, or bake that Python tree into the build image;
  - then rerun `perf/decode-kit-32rows`; if acceptance still collapses, reject.
- [ ] Next performance branches (not created yet):
  - `perf/mhc-prefill-fusion` — bit-exact `mhc_prefill_post_li` + `coef`/`mega`.
  - `perf/moe-prefill-tc` — tensor-core EXL3 routed-MoE prefill kernel; tolerance self-check and new baseline.
  - `perf/engram-512b` — 512-byte O_DIRECT Engram spans, wider read-ahead, dedup, async chunk-0.
  - `perf/p2b-wide` — only if a native 24/32-row decode path is unblocked and still shows a split-path loss.
  - `perf/sparse-markov` — top-k 1024 gathered Markov bias.
  - `perf/attention-indexer` or `perf/mxfp8-dense` — only after the prefill phase profile says attention/indexer or dense EXL3 is the bottleneck.

## Agent prompts

- [x] First-round prompt: `docs/perf/AGENT-TEST-PROMPT.md`.
- [x] Follow-up prompt: `docs/perf/AGENT-TEST-PROMPT-FOLLOWUP.md`.
- [x] Both rounds executed; evidence under `runs/perf/`.

## Host-side checks already run on the Pi

- `perf/decode-k5-32rows`: `test_round_rows.py` passes; `bash -n start.sh` passes; `test_scripts.py` has one locale-related failure on this Pi (pre-existing).
- `perf/prefill-pass-8192` / v2: `0075` and `0076` apply after `0074`; `zig build test` on the patched engine passes 429/432, with 3 failures in spill/RDMA tests caused by this Pi’s environment (pre-existing).
- `perf/decode-kit-32rows`: `bash -n scripts/build-kit-32rows.sh` passes; no GPU or Spark command run.
- `perf/nccl-env-adopt`: no code tests; config/docs only.

## Notes

- Do not run Spark commands from the Pi. The agent runs all start/stop/benchmark steps on the Sparks.
- Do not stack branches in one boot. One branch per boot sequence.
- Do not change `.env` permanently; export per boot and restore.
- Update this file and the agent prompts whenever a new branch is added.
