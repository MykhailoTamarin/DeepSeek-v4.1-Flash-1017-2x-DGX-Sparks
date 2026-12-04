You are testing performance branches of the DeepSeek-V4.1-Flash-1017 TensorFold 2x DGX Spark kit.
Work in the kit checkout on the head Spark. The user authorized the restarts and rebuilds needed
for this test; do not touch unrelated services. Do not commit or push; the branches are already on
origin. Do not delete spill stores, checkpoints, or images.

Read `docs/PERF-PORT-2026-12-04.md` on the `perf/port-plan-2026-12-04` branch first. Then run the
tests below in order. Baseline is `develop` at `b5fc65f` / image `5f093eacf193`; the live `.env`
has `SPILL_GIB=64`, `POOL=2236416`, `DISPLAY_KV_MIB=1920`, `PARALLEL=4`,
`TF_DS_PROMPT_WINDOW_ROWS=128`, `TF_FILL_CHUNKS=1 TF_FILL_FIRST=1 TF_FILL_CUT_IN=8192`, the NCCL
bundle in `scripts/local.sh`, `TF_DS_SOLO_OVERHEAD`/`TF_DS_NO_COPIES` unset. Both GPUs at the
2,200 MHz cap. `MODEL=deepseek-v4.1-flash`, `API_KEY=0`.

Preflight: run a 15 s fp16 4096² burn on both Sparks and confirm 2.2-2.4 GHz / 80+ W (a latched GPU runs
700-950 MHz and makes every number meaningless); check `/proc/buddyinfo` orders 9-13 if the box has been up
for days. Safety: use `setsid nohup ./start.sh restart > /tmp/opencode/restart.log 2>&1 < /dev/null &` for
any start/restart; wait for `/health`; run the `LOCAL.md` §4 checks and the temp-0 smoke. Save
`sha256sum .env scripts/local.sh` before and after; restore them byte-identically. Do not run
`prepare.sh` for config-only rows. Do not run `needle.py` unless long-context correctness is in
question. Record every image tag and boot line.

1. Baseline (`develop`): boot checks, `toolcheck`, temp-0 smoke, `exact` 44/44; prefill 8K/32K/64K/
   128K cold 3 reps (unique nonce, `cached=0`), decode 1/2/4 streams 256 tokens 5 reps, short TTFT
   64/100/128 10 reps, 251K/90 s abort retry, cold 60K + short at 8 s.
2. Config grid (`perf/config-grid-2026-12-04`, no rebuild): `PREPARE=0 ./start.sh restart` per row; run A1/A2/A3 (`TF_DS_SOLO_OVERHEAD=1`,
   `TF_DS_NO_COPIES=1`, both), D1/D2/D3 (`TF_FILL_CHUNKS=2`, `TF_FILL_ROUNDS=2/4`, `TF_FILL_CUT_IN=4096`), C
   (`TF_DS_PROMPT_GEMM_ROWS=64/32`), F1/F2/F4 (`NCCL_CUMEM_ENABLE=0 NCCL_CUMEM_HOST_ENABLE=0`,
   `NCCL_MIN_NCHANNELS=8`, `NCCL_IB_MERGE_NICS=0`), E (`TF_DS_IDX_SPLIT=1` at 64K, `=0` at 128K),
   plus the prefetch/side off-rows (`SIDE=0`, `PREFETCH=0`, `ENGRAM_AIO=0`; they are on by default).
   Restart per row; record the table; restore `.env`/`local.sh`. Caveat: `TF_DS_NO_COPIES=1` is workload-dependent (bertho_tp2 reports
   -5.9/-6.0% at 4 streams on repetitive prompts and -3.6% 224K prefill, byte-identical); test
   4-stream repetitive/code prompts and a 224K prefill before adopting.
3. `perf/cancel-point-ladder` (0076): `PREPARE=1 ./start.sh restart`; 251K/90 s abort 3x; compare
   cached tokens/TTFT with baseline; clean prefill and `exact` 44/44.
4. `perf/prefill-robustness` (0077): build; 251K/90 s abort then a normal request; no 904/stuck
   fork; `exact` 44/44.
5. `perf/decode-depth-overhead` (0078): build once; restart with `TF_DS_DEPTH_OVERHEAD_MS=0/2/4/6/8`;
   1/2/4 streams, fresh and warm; `exact` at the best row.
6. `perf/rdma-poll-every` (0080): build once; restart with `TF_DS_RDMA_POLL_EVERY=1` (control), `8`,
   `64`; decode 1/4 streams at 8K/125K code/prose; `exact` 44/44; 30-minute soak; check the first
   request after a 2 s quiet spell is not delayed.
7. `perf/pool-mask-fastpath` (0081): build; cold 8K/32K/64K/128K vs the live `0075` image; `exact`
   44/44; boot scratch/arena unchanged. Do not test 8,192-row passes: rejected in `LOCAL.md` §6.2
   (`perf/prefill-pass-8192-v2`, +0.4-2.2% at +2.4 GiB arena).
8. Restore `develop` and the original `.env`/`local.sh`; `PREPARE=1 ./start.sh restart`; verify boot,
   `toolcheck`, smoke, `exact` 44/44; report the final state.

For each branch report: branch/commit, image tag, boot lines, config diff, baseline-vs-branch table,
`exact`/`toolcheck`/smoke, memory and memguard/stall/pair events, and adopt/reject/hold with the
reason. Include exact commands and raw numbers. Do not merge or push.
