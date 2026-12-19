# Branch report — `perf/ds41-prefill-decode-ports` on 2 x DGX Spark (2026-12-19)

Branch base: `e6cdc26` (`develop-1214`). Tested commits: `7637037` original branch tip through
`1a29629` (all fixes below). Model: `Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw`,
`ENGRAM_PACKED=1`, `ENGRAM_AIO=0`, production FP8 MoE/dense on, `CONTEXT=1048576`, `POOL=3276800`,
`PARALLEL=4`, `SPILL_GIB=64`, `API_KEY=1`, `DRAFTS=1` unless stated.

## Images / environment

| Item | Value |
| --- | --- |
| Pre-branch baseline image | `tensorfold-dsv41:exl3-tp2-fcda1fc9611c` (`sha256:71b25a8379ec...`, label `tf.patches=fcda1fc9611c`) |
| First branch build | `tensorfold-dsv41:exl3-tp2-048c3ae0e403` (unmodified `0086`–`0088`) |
| Gate-bit-exact build | `tensorfold-dsv41:exl3-tp2-f193de6b0c2c` |
| Final image | `tensorfold-dsv41:exl3-tp2-08d56e64eded` (`sha256:b1f33c103bd6...`, label `tf.patches=08d56e64eded`), identical on head and worker |
| Engine | TensorFold `fbbc97132cd0` + 74 engine patches + 3 inputs patches, kit `kit-abe07c7d`, Zig 0.17.0 |
| Nodes | head `spark-6b20` 192.168.88.56, worker `gx10-abdb` 192.168.88.57 |
| Final state | Cluster stopped on both Sparks (`./stop.sh` rc=0); old images and downloaded models kept |

Memory: baseline `MemAvailable` 7.8 GiB head / 7.8 GiB worker; final default boot 8.0 GiB head /
9.0 GiB worker; FP8-Engram arm 7.4 GiB head / 9.0 GiB worker; memguard floor 2.5 GiB. No memguard
kill, stall, pair-broken, or OOM observed.

## Gates

| Gate | Result | Evidence / notes |
| --- | --- | --- |
| B1 image build + worker copy + start + health | PASS | `build-fix.log`, `build-streamfix.log`, `image.txt`; first build failed in `0087` (Zig shadowing `param_open`) and was fixed; final image `08d56e64eded` built, copied, both ranks ready in ~50 s |
| B2 host `zig build test --summary all` | PASS | `host-tests-final.log`: `23/23 steps succeeded; 652/652 tests passed` |
| S1 start/log gate | PASS | both ranks `Engram tables: /engram (packed per-rank shards)`, no `DISABLED`/memguard/stall/pair-broken; FP8 self-check lines observed at boot |
| S2 smoke | PASS | `smoke-new.txt`, `smoke-fp8engram.txt`: all checks PASS |
| C1 defaults exactness vs baseline | PARTIAL / nondeterministic | `exact-compare.txt` (fixed native gate): 29/39 ok, 10 token-hash differences + intra-run flags; `exact-gate0-compare.txt` (Triton): 30/39 ok, 9 differences; identical-config rerun `exact-repro-compare.txt`: 33/39 ok. The same prompts vary run-to-run; baseline itself failed its own `solo_8 == conc_8` intra-run check. Remaining variance is pre-existing engine/FP8/concurrency nondeterminism, not a fixed native-gate mismatch (see C2). |
| C2 native gate bit-exact vs Triton | PASS (kernel), end-to-end masked by nondeterminism | `gate-kernel-bitexact.log`: direct GPU comparison of `tf_ds_engram_gate` vs kit Triton cubin `_engram_gate` on identical random BF16/F32 inputs, `R=1,2,4,8,16`, D=5120: **0/634,880 output differences**. End-to-end `exact.py` gate1 vs gate0 (`exact-gate-compare.txt`) still shows 17 problems because identical-config runs already differ (e.g. `exact-new` vs `exact-new2` 11 problems). |
| C3 validate / toolcheck / needle | PASS | `validate-new.txt` all passed (video SKIP no PyAV); `toolcheck-new.txt` OK; `needle-new.txt`: 194,871 tok, 68.4 s, `'violet-harbor-7291': CORRECT` |
| C4 drafted-vs-plain parity | PASS for validate; exact nondet | `validate-drafts0-compare.txt`: 8/8 saved replies equal, all passed; `exact-drafts-compare.txt` differs on 16 problems (same nondeterminism as C1) |
| C5 `tool_choice: none` prefix behavior | PASS | local Pi client through SSH tunnel to head (`c5-test.json`): prompt tokens auto/none **5876 = 5876**, none returned `'42'` with no `tool_calls`, repeat `none` `cached_tokens=4096`, `/tokenize` 5870 = 5870, Anthropic countTokens 5871 = 5871 |
| C6 DSML orphan recovery / streaming | PASS after fix | host tests pass; `toolcheck` OK; live OpenAI streaming tool call `add_tags` streamed 6 chunks, `finish=tool_calls`, parsed args `{doc_id:42,tags:[urgent,finance,q3]}`. First live stream revealed a rank-0 panic in new `nextParamOrOrphan` when no parameter opener was visible yet (`tool_stream.zig`); fixed to wait for more text, rebuilt; final c5 stream passes and server stays up. |
| C7 opt-in FP8 Engram `ENGRAM_WKV_FP8=1` | PASS | both ranks log `engram wkv: quantized to FP8 E4M3 + per-row FP32 scale on upload (layers.1/14.engram.wkv.weight)` (`fp8engram-grep.txt`); smoke/validate/toolcheck/needle pass; `exact-fp8engram`: 39 cases, 0 errors, lossy differences expected (`exact-compare-fp8engram.txt` 40 problems incl. intra-run); no crash/NaN/CUDA error |
| P1 default branch vs baseline | PASS (within noise) | default now Triton gate. Prefill (`bench-compare-default.txt`): 8K -0.4%, 32K -1.1%, 64K -1.7%, 128K -1.3% tok/s; decode/multi (`decode-compare-default.txt`): single -4.6%, x1 -4.0%, x2 +2.1%, x4 +5.2%; all errors 0 |
| P2 native CUDA gate A/B | PASS / default changed to `0` | Fixed native gate is bit-exact (`gate-kernel-bitexact.log`), but Triton cold prefill is faster (`bench-gate-cold-compare.txt`): 8K +2.4%, 32K +1.6%, 64K +1.4%, 128K +3.1% tok/s vs native; decode/multi mixed (+1%..+15% multi for Triton vs native). Default `CUDA_FUSE_DEC` changed to `0`; `1` remains opt-in. |
| P3 FP8 Engram A/B vs default Triton | PASS (recorded) | cold prefill (`bench-fp8-compare.txt`): 8K +1.3%, 32K +1.5%, 64K +2.1%, 128K +1.4% tok/s, TTFT -1.3..-2.0%; decode (`decode-fp8-compare.txt`): single +2.8%, x1 +1.1%, x2 -6.4%, x4 -12.7% (multi variance high; `accepted_over_drafted` unavailable in tool output). Kept opt-in default `0`. |
| P4 prefix cache with `none` | PASS | `tool-choice-none/c5-test.json`: repeated `none` cached 4096 tokens; `auto` and `none` same prompt token count (5876) confirms tools stay rendered |
| Memory/stability | PASS | all arms errors 0, no crash/NCCL/pair-broken/memguard kill; available memory 7.4–8.2 GiB head, 9.0–9.1 GiB worker |
| Container/recipe tests | PASS | `scripts/test_scripts.py` 35/35, `tools/test_pool_settings.py` 2/2, `tools/test_validate.py` 28/28, `bash -n`/`py_compile` clean |

## Performance tables (medians, cold prefill where noted)

Prefill tok/s (TTFT s):

| Size | Baseline `fcda1fc` | Branch default (Triton gate) | Native gate `CUDA_FUSE_DEC=1` | FP8 Engram `ENGRAM_WKV_FP8=1` |
| --- | --- | --- | --- | --- |
| 8K | 2867.9 (2.68) | 2855.7 (2.70) | 2788.8 (2.75) | 2892.2 (2.65) |
| 32K | 3086.1 (9.94) | 3053.1 (10.05) | 3005.1 (10.21) | 3100.3 (9.89) |
| 64K | 3123.7 (19.63) | 3070.0 (19.97) | 3027.3 (20.26) | 3133.0 (19.58) |
| 128K | 2978.9 (41.18) | 2941.3 (41.70) | 2853.4 (42.99) | 2981.1 (41.15) |

Decode / multi medians (tok/s):

| Arm | decode | multi x1 | multi x2 | multi x4 |
| --- | --- | --- | --- | --- |
| Baseline | 57.43 | 58.61 | 85.70 | 131.30 |
| Native gate defaults (`new`) | 55.66 | 55.70 | 83.47 | 119.76 |
| Triton gate / final default (`gate0`) | 54.80 | 56.25 | 87.50 | 138.11 |
| FP8 Engram (`ENGRAM_WKV_FP8=1`) | 56.36 | 56.84 | 81.94 | 120.55 |

Notes: baseline/new prefill used salt `868800`; Triton-gate cold rerun used `868899` (head cache
persisted across restarts, so the first `gate0` salt `868800` run hit prompt cache and was discarded
from the A/B); FP8 Engram used `868900`. Decode/multi report median of 3 reps; the tool notes
different random salts per decode arm; `decode.accepted_over_drafted` was `None` in the tool summary.

## Fixes made (commits pushed to `perf/ds41-prefill-decode-ports`)

1. `86d5d90` — `tools/validate.py`: send `Authorization` from `API_KEY` / `API_KEY_FILE` like the other tools; baseline `validate.py` failed with `invalid_api_key` under `API_KEY=1`.
2. `2bebd33` — `zig/patches/0087...`: renamed helper parameter `param_open` → `opener`; first image build failed with 4 Zig "parameter shadows declaration" errors in `tool_parse.zig`.
3. `5071062` — `zig/patches/0088...`: rewrote native `tf_ds_engram_gate` to match Triton bit-for-bit: clamp `1e-6` (not 0.0), per-thread FMA accumulation, 8-lane ascending reduction, warp butterfly 16/8/4/2/1, cross-warp `(w0+w2)+(w1+w3)`, `1/D` FMA with eps, `sqrt.approx`/`rcp.approx`, exp2 underflow guard, fused BF16 output FMA. Verified 0/634,880 diffs vs kit Triton cubin.
4. `0ebab22`, `1f2cbf0` — `zig/patches/0087...`: `nextParamOrOrphan` must return `.wait` when `limit == null` and no opener is visible yet; previously returned `.none`, and `tool_stream` unwrapped null `d.end.?` on a live streaming tool call (rank 0 panic exit 133). Fixed and updated patch hunk counts/offsets.
5. `1a29629` — `scripts/config.sh`, `.env.example`, docs/README: `CUDA_FUSE_DEC` default `0` after Spark A/B showed native gate 1.4–3.1% slower cold prefill than Triton; native path remains opt-in and bit-exact.
6. Local Pi skill `/home/pi/.config/opencode/skills/spark-testing/SKILL.md`: added optional "run client/bench tools from the Pi against the Spark endpoint" via SSH port-forward + `API_URL`/`API_KEY_FILE`, keeping on-head `spark-job.sh` runs as the default; verified with local `smoke.py` and `bench.py` prefill run.

## Artifacts / leaving state

All raw logs, JSON receipts and comparisons are on the Spark head under
`/home/administrator/DeepSeek-v4.1-Flash-2x-DGX-Sparks/runs/prefill-decode-ports/` (92+ files),
including `REPORT.md`, `image.txt`, `base-image.txt`, `build-error.log`, `build-fix.log`,
`build-streamfix.log`, `host-tests-final.log`, `smoke-*.txt`, `validate-*.txt`, `toolcheck-*.txt`,
`needle-*.txt`, `exact-*.json/.txt/log`, `bench-*.json/.txt`, `decode-*.json/.txt`,
`memory-*.txt`, `gate-kernel-bitexact.log`, `tool-choice-none/c5-test.json`, rank logs and grep
artifacts. No checkpoints, weights, Engram shards, caches, old images, worktrees or receipts were
deleted.
