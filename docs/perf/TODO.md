# perf TODO — branches and Spark validation

Updated: 2026-12-02. No Spark benchmarks were run from the Pi.

## First round (measured 2026-12-02)

| Branch | Verdict | Evidence |
|---|---|---|
| `perf/nccl-env` | **KEEP candidate**: +1.3–1.5% prefill, decode unchanged | `runs/perf/` (`RESULTS.md`, `SESSION.md`) |
| `perf/decode-k5-32rows` | **REJECT**: C4 structured −54.9%; 24-row split had no native variant, acceptance collapsed | `runs/perf/` |
| `perf/prefill-pass-8192` | **REJECT as tested**: `TooManyRows` on every pass >4,096 rows | `runs/perf/` |

`exact.py` on this kit is **44/44** (36 prompt + 8 concurrent/solo), not 36.

## Follow-up branches

| Branch | Type | What it changes | Agent test doc | Status |
|---|---|---|---|---|
| `perf/nccl-env-adopt` | config + docs | adopts the measured NCCL bundle without untestable `NCCL_PROTO` | `docs/perf/nccl-env-adopt.md` | committed, agent confirmation pending |
| `perf/prefill-pass-8192-v2` | engine patches `0075`+`0076` | sizes both prompt Engram AIO rings for 8,192 rows; fixes v1 `TooManyRows` | `docs/perf/prefill-pass-8192.md` | committed, host test run, agent retest pending |
| `perf/decode-kit-32rows` | config + kit tooling | native 17..32-row kit builder; same `ROUND_ROWS=32` config | `docs/perf/decode-kit-32rows.md` | committed, `bash -n` passes, agent test pending |

## Agent prompts

- [x] First-round prompt: `docs/perf/AGENT-TEST-PROMPT.md`.
- [x] Follow-up prompt: `docs/perf/AGENT-TEST-PROMPT-FOLLOWUP.md`.
- [ ] Push the follow-up branches.
- [ ] Agent runs `perf/nccl-env-adopt`, `perf/prefill-pass-8192-v2`, `perf/decode-kit-32rows`.
- [ ] Collect evidence under `runs/perf/<branch>/`; mark keep/reject/follow-up.
- [ ] Update this TODO with the verdicts.

## Next branches (not created yet)

- [ ] `perf/mhc-prefill-fusion` — bit-exact `mhc_prefill_post_li` + `coef`/`mega`.
- [ ] `perf/moe-prefill-tc` — tensor-core EXL3 routed-MoE prefill kernel; tolerance self-check and new baseline.
- [ ] `perf/engram-512b` — 512-byte O_DIRECT Engram spans, wider read-ahead, dedup, async chunk-0.
- [ ] `perf/p2b-wide` — native 24/32-row decode MoE kernel, only if the native-kit branch still shows a split-path loss.
- [ ] `perf/sparse-markov` — top-k 1024 gathered Markov bias.
- [ ] `perf/attention-indexer` or `perf/mxfp8-dense` — only after the prefill phase profile says attention/indexer or dense EXL3 is the bottleneck.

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
