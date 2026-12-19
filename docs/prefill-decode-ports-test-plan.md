# Test plan — prefill/decode backports `0086`–`0088` (Spark agent)

Branch: `perf/ds41-prefill-decode-ports` (from `develop-1214` at `e6cdc26`).
Engine patches: `0086-server-tool-choice-none-keep-prompt-tools.patch`,
`0087-dsv41-dsml-orphan-param-recovery.patch`,
`0088-dsv41-engram-fp8-and-native-cuda.patch` (apply in filename order on `TF_REF=fbbc971`).
Model: `Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw` with `ENGRAM_PACKED=1`,
`ENGRAM_AIO=0`, production FP8 paths on (`TF_DS_MOE_PREFILL_FP8=1`, `TF_DS_LINEAR_FP8=1`).
New recipe knobs: `ENGRAM_WKV_FP8=0` (opt-in) and `CUDA_FUSE_DEC=1` (default native CUDA gate).

**Agent authority:** this plan is a directive to the Spark testing agent. You are authorized to
build, restart, test, edit `zig/patches/0086…0088`, recipe code/tests/defaults/docs, commit, and
push to `perf/ds41-prefill-decode-ports` **without asking questions**, until all gates pass or a
hard external blocker is proven. The authoring Pi had no GPU/nvcc and did not reach the pair, so
the CUDA source in `0088` (`zig/kernels/cuda/engram_fp8.cu`) has **not** been compiled on a Spark
yet; the first image build is a real gate. Fix any failure at the source (patch file, not the
engine checkout inside the image), rebuild, and re-run the gate. Never disable a test, loosen a
gate, or hide a failure with a runtime switch.

Save every artifact under `runs/prefill-decode-ports/` (create it) and keep raw receipts. Do not
delete checkpoints, weight files, Engram shards, the kit, caches, images, or old evidence.

## 0. What is being tested

| Patch | What it changes | Switch / recipe knob | Default |
| --- | --- | --- | --- |
| `0086` (port of PR #277) | `tool_choice: "none"` (OpenAI `"none"` and Anthropic `{"type":"none"}`) keeps offered tools in the rendered prompt so the session prefix cache stays warm, while `tool_specs.active` still hides tools from the reply. `chat.Input.prompt_tools`/`renderedTools`, prompt rendering/system-prefix/`tools_json`/prompt bytes, `/tokenize`, Anthropic `countTokens` use rendered tools. Host test in `tool_specs.zig`. | none (always on) | on |
| `0087` (port of PR #262 parser recovery + lane-host test fix) | Whole parser (`tool_parse.zig`) and streaming parser (`tool_stream.zig`) recover a valid DSML invoke after a self-aborted orphan parameter opener (e.g. `<｜DSML｜ parameter name<|/dev/null>` with no `="`), while an orphan-only invoke stays malformed/held. Tests in `tool_parse_test.zig` and `tool_stream.zig`. Also fixes the prefill-interleave slice test in `lane_host.zig` to record `w.host.core.steps` instead of `w.target.rounds`. | none (always on) | on |
| `0088` (port of PR #263 / main `0114`) | FP8 Engram `wkv` (`engram_fp8.cu` + `engram_fp8.zig`): load-time BF16→E4M3 + per-row FP32 scale quantizer; streaming decode kernels for `R <= 16`; dynamic-X quantizer + QMMA.16832 prefill kernels for `R > 16`; `ops.engramFp8Gemm`, `prompt` scratch `engram_xq/xs`, grouped/mmRows/groupedRotated/dedup/linearBytes wiring, `weights.plainLinear` upload quantization. Native CUDA Engram gate `tf_ds_engram_gate` (adapted from main `dsv41_engram_fuse_dec` to separate input/output pointers and `clamp = 0.0f`) replaces Triton `_engram_gate` on supported shapes in `prompt.engramApply` and `round.stretch`; falls back to Triton if disabled, unsupported shape, or kernel missing. | `ENGRAM_WKV_FP8` → `TF_DS_ENGRAM_WKV_FP8`; `CUDA_FUSE_DEC` → `TF_DS_CUDA_FUSE_DEC` | `ENGRAM_WKV_FP8=0`; `CUDA_FUSE_DEC=1` |

Not ported here (do not try to enable): PR #262 kernel optimizations (`router_gemv`, `x3ld_epi`,
`top_k` Markov) and PR #263 `x3seg.rot_in`/`router_group_rot` (kernels absent from the
develop-1214 kit/Triton engine); PR #257 selective experiments are not implemented.

### Environment variables used by this plan

| Variable | Values | Where to set | Notes |
| --- | --- | --- | --- |
| `ENGRAM_WKV_FP8` | `0` (default) / `1` | env prefix, `.env`, or `scripts/local.sh`; forwarded to both ranks as `TF_DS_ENGRAM_WKV_FP8` | `1` is lossy (source PR cos ~0.9996), opt-in. `0` keeps the BF16 cuBLAS plain path. |
| `CUDA_FUSE_DEC` | `1` (default) / `0` | env prefix, `.env`, or `scripts/local.sh`; forwarded to both ranks as `TF_DS_CUDA_FUSE_DEC` | `1` native CUDA gate; `0` Triton fallback. Both ranks must agree. |
| `TF_DS_MOE_PREFILL_FP8`, `TF_DS_LINEAR_FP8` | `1` (production) / `0` | env prefix / `.env` | Existing FP8 switches; `0` isolates the lossless 0086/0087 paths and gate. |
| `ENGRAM_PACKED`, `ENGRAM_AIO` | `1`, `0` | `.env` / recipe | Keep production defaults; 0088 works with either packed or safetensors Engram tables. |
| `DRAFTS` | `1` / `0` | env prefix / `.env` | Drafted-vs-plain parity gate. |
| `PARALLEL`, `CONTEXT`, `POOL`, `SPILL_GIB`, `DISPLAY_KV_MIB` | as `.env.example` | `.env` / recipe | Do not change between A/B arms. |
| `API_KEY`, `HF_TOKEN` | secrets | never commit/print | Use `tools/client.py`'s key handling. |

Do not permanently edit `.env`; pass per-boot variables on the command line
(`ENGRAM_WKV_FP8=1 ./start.sh restart`) and restore any temporary edit. `start.sh` validates the
two new knobs as `0`/`1` and forwards both to both ranks; raw `TF_DS_ENGRAM_WKV_FP8` and
`TF_DS_CUDA_FUSE_DEC` exports are mapped through the recipe knobs.

## 1. Preconditions and baseline capture (before rebuilding)

On the head Spark (SSH from the Pi; keep GPU work on the Spark head):

```bash
cd <recipe-checkout>
git fetch origin
git status -sb
git log --oneline -3
docker ps --format '{{.Names}} {{.Image}} {{.Status}}'
free -h | head -2
df -h ~ | tail -1
```

Read the branch files (`AGENT.md`, `docs/prefill-decode-ports.md`,
`zig/patches/README.md`, `.env.example`). Confirm the checkout is on
`perf/ds41-prefill-decode-ports` and the worktree is clean (keep untracked `runs/` evidence).
Check the host tests and patch count:

```bash
ls zig/patches/*.patch | wc -l                         # 74 patch files (0001-0088 with gaps)
git rev-parse HEAD | tee runs/prefill-decode-ports/branch-commit.txt
DRY_RUN=1 ./start.sh | tail -40                        # image tag and both docker commands
```

Capture the pre-branch baseline on the `develop-1214` image **before** rebuilding. If the live
serve is not the pre-branch image, start that image/branch first (one branch per boot sequence;
never stack branches) and then record:

```bash
mkdir -p runs/prefill-decode-ports
docker ps --format '{{.Names}} {{.Image}}' | tee runs/prefill-decode-ports/base-containers.txt
docker image inspect -f '{{.Id}} {{index .Config.Labels "tf.patches"}}' \
  "$(docker inspect -f '{{.Image}}' "$(docker ps --format '{{.Names}}' | head -1)")" \
  | tee runs/prefill-decode-ports/base-image.txt
python3 tools/smoke.py --json runs/prefill-decode-ports/smoke-base.json | tee runs/prefill-decode-ports/smoke-base.txt
python3 -I tools/exact.py record --out runs/prefill-decode-ports/exact-base.json --label base \
  | tee runs/prefill-decode-ports/exact-base.log
python3 -I tools/bench.py --suite prefill --prefill-sizes 8k,32k,64k,128k --reps 3 \
  --salt 868800 --out runs/prefill-decode-ports/bench-base.json --label base \
  | tee runs/prefill-decode-ports/bench-base.txt
python3 -I tools/bench.py --suite decode,multi --streams 1,2,4 --reps 3 \
  --out runs/prefill-decode-ports/decode-base.json --label base \
  | tee runs/prefill-decode-ports/decode-base.txt
```

Also save a baseline `validate.py` reply set for the drafted-vs-plain check (`DRAFTS=1`):

```bash
python3 tools/validate.py http://127.0.0.1:8888 --model DeepSeek-V4.1-Flash-1214 \
  --save runs/prefill-decode-ports/validate-base-drafts1.json \
  | tee runs/prefill-decode-ports/validate-base.txt
```

Record `free -h`/`scripts/memavail.sh`, the effective `.env`/env, image tag, kit id, and GPU clocks.
Keep the old image tag on both Sparks for rollback. Stop the old serve before rebuilding
(`./stop.sh`).

## 2. Build gate (first real compile of `0088` CUDA)

`0088` adds `zig/kernels/cuda/engram_fp8.cu` (quantizer, decode kernels, QMMA kernels, native
gate) and `zig/src/families/dsv41/engram_fp8.zig`. Rebuild the image from the branch; a changed
patch hash makes `./start.sh restart` run `scripts/prepare.sh`. Run it detached:

```bash
setsid nohup ./start.sh restart > runs/prefill-decode-ports/build-start.log 2>&1 < /dev/null &
```

Wait for `/health` and record the new image tag in `runs/prefill-decode-ports/image.txt`.

**Gate B1:** image builds on the head, is copied to the worker, both ranks start, `/health`
answers. The old image remains on both Sparks.

Host test gate (re-run if any patch changed; also run once on the fresh branch):

```bash
# Fresh engine checkout at TF_REF with all zig/patches/*.patch applied in filename order, then:
# inside the serving image (CPU-only, no --gpus) or with Zig 0.17.0:
zig build test --summary all 2>&1 | tee runs/prefill-decode-ports/host-tests.log
```

**Gate B2:** `zig build test` passes 100% (every test passes, zero failures). On the Pi the
complete series passed `23/23 steps succeeded; 483/483 tests passed`; confirm the new tests ran
(`tool_specs` `tool_choice none`, `tool_parse_test` orphan recovery, `tool_stream` orphan
streaming, `engram_fp8` layout/env test, `lane_host` prefill-interleave slice test).

If the image build fails:

- Save the full compiler output under `runs/prefill-decode-ports/build-error.log`.
- Likely spots: `engram_fp8.cu` includes `qmm_frag.cuh` and defines local PTX helpers
  (`smem_u32`, `cp16z_u32`, `cp_commit`, `cp_wait`, `ld_nc_evict_pol`, `ld_nc_evict`) plus the
  `ef_*` gate helpers; `__CUDA_ARCH__ >= 890` / `__nv_cvt_float2_to_fp8x2` / `cvt.rn.f16x2.e4m3x2`
  on sm_121; `tf_ds_engram_*` symbol names and `__launch_bounds__`/shared-memory sizes; the
  `engram_fp8` fatbin entry in `zig/build/cuda.zig` / `zig/src/cuda/kernels.zig`; `Kernels.load`
  symbol names in `engram_fp8.zig`; `ops.load` loading the module and `weights.plainLinear`
  quantizer stream/buffer wiring.
- Fix `zig/patches/0088-dsv41-engram-fp8-and-native-cuda.patch` (do not hand-edit the engine
  checkout inside the image), commit and push the branch, then rebuild. The image hash changes
  with patch bytes.
- Do not change runtime settings to work around a compile failure.

## 3. Start / log gate

After a successful build (defaults: `ENGRAM_WKV_FP8=0`, `CUDA_FUSE_DEC=1`):

```bash
docker logs <rank0-container> 2>&1 | tee runs/prefill-decode-ports/rank0-start.log
ssh <worker> docker logs <rank1-container> 2>&1 | tee runs/prefill-decode-ports/rank1-start.log
grep -E 'READY|engram|moe prefill fp8|linear fp8|engram wkv|DISABLED|self-check|memguard|stall|pair-broken' \
  runs/prefill-decode-ports/rank0-start.log runs/prefill-decode-ports/rank1-start.log
python3 tools/smoke.py --json runs/prefill-decode-ports/smoke-new.json \
  | tee runs/prefill-decode-ports/smoke-new.txt
```

**Gate S1:** both ranks ready; packed Engram shards attached; FP8 MoE and dense self-checks
`ok`; no `DISABLED`/self-check failure, no `memguard` kill, no `pair-broken`/stall; `/health`
answers. With `ENGRAM_WKV_FP8=1` the log must show
`engram wkv: quantized to FP8 E4M3 + per-row FP32 scale on upload (...)` for the Engram `wkv`
weights on both ranks; with `ENGRAM_WKV_FP8=0` that line must be absent.

**Gate S2:** `tools/smoke.py` exits 0, all smoke checks PASS. Check `MemAvailable` on both
Sparks (`free -h` / `scripts/memavail.sh`).

## 4. Correctness gates

### 4.1 Defaults: exactness against baseline (0086 + 0087 + native gate)

The default branch (`ENGRAM_WKV_FP8=0`, `CUDA_FUSE_DEC=1`) should produce the same replies as the
pre-branch image for requests without `tool_choice: none` and without malformed DSML:

```bash
./start.sh restart
python3 -I tools/exact.py record --out runs/prefill-decode-ports/exact-new.json --label new \
  --like runs/prefill-decode-ports/exact-base.json | tee runs/prefill-decode-ports/exact-new.log
python3 -I tools/exact.py compare runs/prefill-decode-ports/exact-base.json \
  runs/prefill-decode-ports/exact-new.json | tee runs/prefill-decode-ports/exact-compare.txt
```

**Gate C1:** `exact.py compare` exits 0 (every case's `token_sha` equal). If it differs:

- Re-run with `CUDA_FUSE_DEC=0` (Triton gate) and compare; if Triton matches baseline but
  `CUDA_FUSE_DEC=1` does not, the native gate is not bit-exact — fix `tf_ds_engram_gate` in
  `0088` (check separate input/output pointers and strides, `clamp = 0.0f`, `eps`, `sqrt_d`,
  `hc = 4` / `en = 5 * hidden` layout, BF16 rounding and reduction order) and rebuild, or (only
  if proven impossible) set `CUDA_FUSE_DEC` default to `0` and document why.
- Re-run with `TF_DS_MOE_PREFILL_FP8=0` and/or `TF_DS_LINEAR_FP8=0` to separate pre-existing FP8
  atomic-order variance from this branch. A mismatch confined to the native gate is a **fail**;
  fix it. A mismatch that persists with the gate off and FP8 off points at `0086`/`0087` or the
  patch series — isolate and fix.

Also run the native-gate A/B exact check directly on the branch:

```bash
CUDA_FUSE_DEC=1 ./start.sh restart   # record exact-gate1.json
CUDA_FUSE_DEC=0 ./start.sh restart   # record exact-gate0.json
python3 -I tools/exact.py compare runs/prefill-decode-ports/exact-gate1.json \
  runs/prefill-decode-ports/exact-gate0.json
```

**Gate C2:** `CUDA_FUSE_DEC=1` and `0` give identical token hashes (native gate bit-exact vs
Triton).

### 4.2 Production quality gates (defaults)

```bash
./start.sh restart
python3 tools/validate.py http://127.0.0.1:8888 --model DeepSeek-V4.1-Flash-1214 \
  --save runs/prefill-decode-ports/validate-new.json | tee runs/prefill-decode-ports/validate-new.txt
python3 tools/toolcheck.py | tee runs/prefill-decode-ports/toolcheck-new.txt
python3 tools/needle.py | tee runs/prefill-decode-ports/needle-new.txt
```

**Gate C3:** `validate.py` PASS, `toolcheck.py` OK, `needle.py` PASS.

### 4.3 Drafted-vs-plain parity

```bash
DRAFTS=1 ./start.sh restart
python3 tools/validate.py http://127.0.0.1:8888 --model DeepSeek-V4.1-Flash-1214 \
  --save runs/prefill-decode-ports/validate-drafts1.json \
  | tee runs/prefill-decode-ports/validate-drafts1.txt
DRAFTS=0 ./start.sh restart
python3 tools/validate.py http://127.0.0.1:8888 --model DeepSeek-V4.1-Flash-1214 \
  --compare runs/prefill-decode-ports/validate-drafts1.json \
  | tee runs/prefill-decode-ports/validate-drafts0-compare.txt
```

Also record greedy `exact.py` with `--drafts on` and `--drafts off` and compare; token hashes
must match. **Gate C4:** all saved replies equal between drafted and undrafted; no failures.

### 4.4 `tool_choice: none` prefix behavior (0086)

With tools offered and a long system/message prompt, verify:

- `tool_choice: "none"` returns text and **no** `tool_calls`;
- its `usage.prompt_tokens` equals the same request with `tool_choice: "auto"` (tools are still
  rendered into the prompt);
- a repeat request with `tool_choice: "none"` reports cached tokens (prefix cache warm);
- `/tokenize` with `tools` + `tool_choice: "none"` gives the same token count as with `auto`;
- the Anthropic `/v1/messages/count_tokens` path (if used by the recipe) agrees for the same
  request; normal `toolcheck.py`/`validate.py` tool calls still pass.

Use `tools/client.py` or a small Python request; save the JSON receipts under
`runs/prefill-decode-ports/tool-choice-none/`. **Gate C5:** all checks pass; no tool call on
`none`; prompt token counts equal between `none` and `auto`.

### 4.5 DSML orphan parameter recovery (0087)

- Confirm the host tests pass: `tool_parse_test` `DSML recovers a valid invoke after an aborted
  orphan parameter opener and rejects orphan-only invokes` and `tool_stream` `DSML streams a
  valid invoke after an aborted orphan parameter opener; an orphan-only invoke is held`.
- Live check: normal tool calls and streamed tool calls still work (`toolcheck.py`, plus a
  streaming request with tools if `tools/validate.py` doesn't cover streaming). If the model
  emits malformed DSML, check logs for the expected parse/stream behavior and that no call is
  invented for an orphan-only invoke. **Gate C6:** host tests pass and live tool calls stream
  correctly.

### 4.6 Opt-in FP8 Engram `wkv` (`ENGRAM_WKV_FP8=1`)

```bash
ENGRAM_WKV_FP8=1 ./start.sh restart
# logs must show "engram wkv: quantized to FP8 E4M3 + per-row FP32 scale on upload (...)"
python3 tools/smoke.py --json runs/prefill-decode-ports/smoke-fp8engram.json \
  | tee runs/prefill-decode-ports/smoke-fp8engram.txt
python3 tools/validate.py http://127.0.0.1:8888 --model DeepSeek-V4.1-Flash-1214 \
  --save runs/prefill-decode-ports/validate-fp8engram.json \
  | tee runs/prefill-decode-ports/validate-fp8engram.txt
python3 tools/toolcheck.py | tee runs/prefill-decode-ports/toolcheck-fp8engram.txt
python3 tools/needle.py | tee runs/prefill-decode-ports/needle-fp8engram.txt
python3 -I tools/exact.py record --out runs/prefill-decode-ports/exact-fp8engram.json \
  --label fp8engram --like runs/prefill-decode-ports/exact-base.json \
  | tee runs/prefill-decode-ports/exact-fp8engram.log
python3 -I tools/exact.py compare runs/prefill-decode-ports/exact-new.json \
  runs/prefill-decode-ports/exact-fp8engram.json \
  | tee runs/prefill-decode-ports/exact-compare-fp8engram.txt
```

`ENGRAM_WKV_FP8=1` is lossy (source PR cos ~0.9996), so some greedy token differences are expected;
do **not** require bit-identity against the BF16 path. **Gate C7:** no crash/NaN/CUDA error; smoke,
`validate`, `toolcheck` and `needle` pass; record the number and kind of exact differences.
Exercise both prefill (`R > 16`, QMMA path) and decode (`R <= 16`, streaming decode path) with the
`validate.py` long prompt and `exact.py` cases. If outputs are garbage/NaN or the process fails,
fix the `0088` quantizer/decode/QMMA kernels, scratch layout (`engram_xq/xs`), strides, or BF16
output + `ops.toF32` widening; rebuild and re-run. If it cannot be made correct/beneficial, keep
`ENGRAM_WKV_FP8=0` as default (already) and report the blocker; the opt-in path must not break
defaults.

## 5. Performance gates (production config, fixed salts)

Restart between arms so the prompt cache does not carry across arms; use fresh nonces/salts for
cold prefill; record medians and prompt/completion tokens, draft acceptance, TTFT, and memory.

### 5.1 Branch defaults vs pre-branch baseline

```bash
./start.sh restart
python3 -I tools/bench.py --suite prefill --prefill-sizes 8k,32k,64k,128k --reps 3 \
  --salt 868800 --out runs/prefill-decode-ports/bench-new.json --label new \
  | tee runs/prefill-decode-ports/bench-new.txt
python3 -I tools/bench.py --compare runs/prefill-decode-ports/bench-base.json \
  runs/prefill-decode-ports/bench-new.json \
  | tee runs/prefill-decode-ports/bench-compare.txt
python3 -I tools/bench.py --suite decode,multi --streams 1,2,4 --reps 3 \
  --out runs/prefill-decode-ports/decode-new.json --label new \
  | tee runs/prefill-decode-ports/decode-new.txt
python3 -I tools/bench.py --compare runs/prefill-decode-ports/decode-base.json \
  runs/prefill-decode-ports/decode-new.json \
  | tee runs/prefill-decode-ports/decode-compare.txt
```

**Gate P1:** record prefill 8K/32K/64K/128K tok/s and TTFT, decode/multi 1/2/4 streams, draft
acceptance, and memory minima; no crash or memguard kill. 0086/0087 are correctness-only and the
gate is bit-exact, so defaults should stay within noise; investigate any consistent >3% regression
with the profile (`RANK1_PROFILE=2`) and fix or report.

### 5.2 Native CUDA gate A/B (`CUDA_FUSE_DEC=1` vs `0`)

Compare `CUDA_FUSE_DEC=1` (default) and `CUDA_FUSE_DEC=0` (Triton) on prefill 8K/32K/64K/128K and
decode 1/2/4 streams (3 reps, restart between arms). **Gate P2:** native gate is equal-or-faster
(or its cost/benefit is recorded); no regression/errors. If it is slower, either optimize/fix the
kernel or set `CUDA_FUSE_DEC` default to `0` and document the decision.

### 5.3 Opt-in FP8 Engram `wkv` A/B (`ENGRAM_WKV_FP8=1` vs `0`)

Compare prefill 8K/32K/64K/128K and decode 1/2/4 streams with `ENGRAM_WKV_FP8=1` vs default `0`
(restart between arms; production FP8 MoE/dense on). **Gate P3:** record tok/s/TTFT/decode and
draft acceptance; report the gain/loss and memory. Since the path is lossy and opt-in, keep
`ENGRAM_WKV_FP8=0` default unless the pair owner adopts it; do not change the default without
evidence and documentation.

### 5.4 `tool_choice: none` prefix cache A/B (0086)

On the branch, send a long prompt with tools twice: first `tool_choice: "auto"`, then
`tool_choice: "none"` (same messages/tools), and compare `cached_tokens`/TTFT against the
pre-branch image (where `none` re-rendered without tools and missed the prefix). **Gate P4:**
record cached tokens/TTFT; with 0086 the `none` request reuses the prefix (cached tokens > 0,
TTFT near a cache hit).

### 5.5 Memory / stability

Record `free -h` / `scripts/memavail.sh` before/after each arm; check both ranks' logs for
`memguard`, `stall`, `pair-broken`, `DISABLED`, NCCL timeout, OOM/swap. Save `runs/prefill-decode-ports/memory.txt`.
No memguard kill; `MemAvailable` stays above `MEMGUARD_GIB`.

## 6. Failure handling / triage

- **Build failure:** fix `zig/patches/0088-dsv41-engram-fp8-and-native-cuda.patch` (CUDA or Zig
  wiring), commit, push, rebuild; keep the original compiler error in `build-error.log`.
- **Host test failure:** fix the code or test in the patch (never skip a test); re-run the full
  `zig build test` on a fresh `fbbc971` checkout with all patches; commit/push. The `0087`
  `lane_host` counter fix must stay.
- **Defaults exact mismatch:** isolate with `CUDA_FUSE_DEC=0` (gate vs Triton), then
  `TF_DS_MOE_PREFILL_FP8=0`/`TF_DS_LINEAR_FP8=0` (pre-existing FP8 atomic variance). If native gate
  differs, fix `tf_ds_engram_gate` (layout/strides/eps/sqrt_d/clamp/rounding) and re-run; if it
  cannot be fixed, set `CUDA_FUSE_DEC` default `0` and document. If FP8-off still differs, isolate
  0086/0087 or patch ordering.
- **FP8 Engram failure/NaN:** save logs/receipts; fix `engram_fp8.cu`/`engram_fp8.zig`/prompt/round
  wiring (quantizer scale, packed layout alignment, decode/QMMA tile bounds, `engram_xq/xs`
  scratch, BF16 output + `ops.toF32`); rebuild and re-test. Keep `ENGRAM_WKV_FP8=0` default.
- **Performance regression:** capture bench JSON + `RANK1_PROFILE=2` phase profile; roll back a
  sub-feature by its switch (`ENGRAM_WKV_FP8=0`, `CUDA_FUSE_DEC=0`) or revert the relevant patch
  part and rebuild; keep the old image for rollback.
- **Server/worker failure:** `./stop.sh`; read both ranks' logs; never leave a lone rank running;
  report the failing phase and log lines.

## 7. Final report and handoff

Write `runs/prefill-decode-ports/REPORT.md` with:

1. Branch commit(s) tested, image tag/digest, kit id, config/env per arm, GPU clocks, memory.
2. Gate table: B1 (image build), B2 (host tests pass count), S1 (start/logs), S2 (smoke),
   C1–C7 (exact defaults, gate bit-exactness, validate/toolcheck/needle, drafted-vs-plain,
   tool_choice none, DSML, FP8 Engram), P1–P4 (prefill/decode A/B, gate A/B, FP8 Engram A/B,
   prefix cache), memory/stability — PASS/FAIL and evidence path.
3. Exactness summary (baseline vs defaults, gate 1 vs 0, FP8 Engram vs default with triage).
4. Performance tables (tok/s, TTFT, draft acceptance, memory minima).
5. Any fixes made during the run (commit hashes, files) and remaining risks/next steps.
6. Artifacts and images created; cluster stopped (`./stop.sh`) unless asked to leave it serving.

Commit and push all fixes, docs, and the report to `perf/ds41-prefill-decode-ports` (no
force-push; if the remote advanced, rebase on the remote branch and re-run host tests). Do not
commit `.env` or `scripts/local.sh`.
