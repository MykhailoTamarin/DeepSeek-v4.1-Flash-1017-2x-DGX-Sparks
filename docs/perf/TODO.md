# perf TODO — branches and Spark validation

Updated: 2026-12-02. No Spark benchmarks were run from the Pi.

## Ready branches

| Branch | Type | What it changes | Agent test doc | Status |
|---|---|---|---|---|
| `perf/nccl-env` | env-only | NCCL prefill bundle (`CROSS_NIC`, `MAX_NCHANNELS`, `PROTO`, buffer sizes) | `docs/perf/nccl-env.md` | committed, agent test pending |
| `perf/decode-k5-32rows` | recipe config + kit | `ROUND_ROWS=16..32`; optional 17..32-row kit variants | `docs/perf/decode-k5-32rows.md` | committed, host `test_round_rows.py` passes; agent test pending |
| `perf/prefill-pass-8192` | engine patch `0075` | 8,192-row prompt passes (default 8,192; can set 2,048..8,192); 4,096-row chunk/resume grid unchanged | `docs/perf/prefill-pass-8192.md` | committed; patch applies after 0074; host tests run with pre-existing env failures; agent test pending |
| `perf/agent-test-plan` | docs only | this TODO and `AGENT-TEST-PROMPT.md` | — | committed |

## Agent prompt

- [x] Create the Spark-agent master prompt: `docs/perf/AGENT-TEST-PROMPT.md`.
- [ ] Send the prompt + the three branch names to the Spark agent.
- [ ] Agent runs baseline, then `perf/nccl-env`, `perf/decode-k5-32rows`, `perf/prefill-pass-8192`.
- [ ] Collect evidence under `runs/perf/<branch>/` and mark each branch keep/reject/follow-up.
- [ ] Update this TODO with the agent’s verdicts.

## Next branches (not created yet)

These need implementation/design before they can be handed to the agent:

- [ ] `perf/engram-512b` — 512-byte O_DIRECT Engram spans, wider read-ahead, dedup, async chunk-0.
- [ ] `perf/mhc-prefill-fusion` — bit-exact `mhc_prefill_post_li` + `coef`/`mega`.
- [ ] `perf/moe-prefill-tc` — tensor-core EXL3 routed-MoE prefill kernel; tolerance self-check and new baseline.
- [ ] `perf/p2b-wide` — native 24/32-row decode MoE kernel, only if the decode branch shows the split path is limiting.
- [ ] `perf/sparse-markov` — top-k 1024 gathered Markov bias.
- [ ] `perf/attention-indexer` or `perf/mxfp8-dense` — only after the prefill phase profile says attention/indexer or dense EXL3 is the bottleneck.

## Host-side checks already run on the Pi

- `perf/decode-k5-32rows`: `python3 scripts/test_round_rows.py` passes; `bash -n start.sh` passes; `scripts/test_scripts.py` has one locale-related failure on this Pi (pre-existing).
- `perf/prefill-pass-8192`: `0075` applies cleanly after `0074`; `zig build test` on the patched engine passes 429/432, with 3 failures in spill/RDMA tests caused by this Pi’s environment (pre-existing; not run on the Sparks).
- `perf/nccl-env`: no code; no host tests needed.

## Notes

- Do not run Spark commands from the Pi. The agent runs all start/stop/benchmark steps on the Sparks.
- Do not stack branches in one boot. One branch per boot sequence.
- Do not change `.env` permanently; export per boot and restore.
- Update this file and `AGENT-TEST-PROMPT.md` whenever a new branch is added.
