# Prefill/decode backports (`0086`–`0088`)

Branch: `perf/ds41-prefill-decode-ports` (from `develop-1214` at `e6cdc26`).
This branch ports the previously recommended prefill/decode work from TensorFold `main` onto the
`develop-1214` engine lineage (`fbbc971` + `zig/patches/0001`–`0085`). The engine patches are
`zig/patches/0086-server-tool-choice-none-keep-prompt-tools.patch`,
`zig/patches/0087-dsv41-dsml-orphan-param-recovery.patch` and
`zig/patches/0088-dsv41-engram-fp8-and-native-cuda.patch`; all three apply cleanly on a fresh
`fbbc971` checkout in filename order.

The executable checklist for the Spark testing agent is
[`prefill-decode-ports-test-plan.md`](prefill-decode-ports-test-plan.md); the agent prompt is
[`../AGENT.md`](../AGENT.md).

## Scope and non-goals

- **Ported:** PR #277 (tool_choice none keeps prompt tools), PR #262's DSML parser/streaming
  recovery for aborted orphan parameter openers, and PR #263's FP8 Engram `wkv` kernels plus the
  native CUDA Engram gate.
- **Not ported:** PR #262's kernel optimizations (`router_gemv`, `x3ld_epi`, `top_k` Markov) and
  PR #263's `x3seg.rot_in` / `router_group_rot`; those kernels do not exist in the
  develop-1214 kit/Triton engine. PR #257's selective experiments are not implemented here.
- The existing `0075` (FP8 MoE prefill), `0079` (FP8 dense MLA projections), `0073` (long-context
  prefill) and `0084` (Engram dedup + strided indexer split) patches are kept; they are not
  replaced.

## 0086 — `tool_choice: none` keeps prompt tools (PR #277)

`tool_specs.active` still hides tools from the reply when `tool_choice` is `"none"` (or Anthropic's
`{"type": "none"}`), but `tool_specs.rendered` now keeps the offered tools in the rendered prompt so
a session that toggles between `auto` and `none` keeps the same prefix cache. `chat.Input` gains
`prompt_tools` and `renderedTools()`; `openai.zig` sets `prompt_tools` on a disabling choice;
prompt rendering, system-prefix length, `tools_json`, prompt byte estimation, `/tokenize` and
Anthropic `countTokens` use the rendered tools. A host test covers `active` vs `rendered` for both
OpenAI and Anthropic spellings. No switch; always on.

## 0087 — DSML orphan parameter recovery (PR #262) + test counter fix

`tool_parse.zig` recognises self-aborted orphan parameter openers such as
`<｜DSML｜ parameter name<|/dev/null>` (no `="`): the whole parser skips them when valid parameters
follow and rejects an invoke whose only opener is an orphan; the streaming parser in
`tool_stream.zig` skips them and holds an orphan-only invoke until the whole-reply parse decides.
Tests are added in `tool_parse_test.zig` and `tool_stream.zig` for both DSML spellings and the
streaming path.

The patch also carries a test-only fix in `lane_host.zig`: the prefill-interleave slice test
recorded `w.target.rounds` while the fake backend's `rounds` is not the host's step counter; it now
records `w.host.core.steps`, which keeps the host suite deterministic. No switch; always on.

## 0088 — FP8 Engram `wkv` + native CUDA Engram gate (PR #263 / main `0114`)

New CUDA source `zig/kernels/cuda/engram_fp8.cu` and Zig loader/launcher
`zig/src/families/dsv41/engram_fp8.zig` add:

- **Load-time FP8 weight quantizer** (`tf_ds_engram_quant_fp8`): BF16 `[N, K]` → row-major E4M3
  bytes plus per-row FP32 scales (256-byte aligned layout). `weights.plainLinear` quantizes
  `.engram.wkv.weight` on upload via a temporary CUDA stream/module when `TF_DS_ENGRAM_WKV_FP8=1`
  and stores the pointer in `Linear.fp8`.
- **Decode kernels** (`tf_ds_engram_fp8_decode_r{1,2,3,4,6,8,16}`): streaming GEMV/GEMM for `R <= 16`
  rows, with `L2::evict_first` 128-bit weight loads and SMEM-cached FP32 activations.
- **Prefill kernels** (`tf_ds_engram_quant_x_fp8` + `tf_ds_engram_fp8_qmma_mid/big`): dynamic
  per-row FP8 activation quantization followed by `mma.sync.aligned.m16n8k32` QMMA for `R > 16`.
- **Native Engram gate** (`tf_ds_engram_gate`): adapted from main's `dsv41_engram_fuse_dec` to
  separate input/output pointers and `clamp = 0.0f`; replaces the Triton `_engram_gate` launch in
  `prompt.engramApply` and `round.stretch` when the shape matches (`hc == 4`, hidden multiple of 8,
  `en == 5 * hidden`) and `TF_DS_CUDA_FUSE_DEC` is not `0`. Any unsupported shape or missing kernel
  falls back to Triton.
- **Pipeline wiring**: `ops.engramFp8Gemm`/`ops.engramGate`, `prompt.zig` scratch `engram_xq/xs`,
  grouped/`mmRows`/`groupedRotated` FP8 branches, `dedupProjectSafe` and `linearBytes` skip FP8
  linears, `round.zig` prefetch skip and gate call, `build/cuda.zig` + `src/cuda/kernels.zig`
  embed the `engram_fp8` fatbin.

Switches and defaults (recipe settings forward to both ranks):

| Recipe setting | Engine variable | Default | Meaning |
| --- | --- | --- | --- |
| `ENGRAM_WKV_FP8` | `TF_DS_ENGRAM_WKV_FP8` | `0` | `1` enables FP8 Engram `wkv` (lossy: source PR reports cos ~0.9996); `0` keeps the existing BF16 cuBLAS plain path |
| `CUDA_FUSE_DEC` | `TF_DS_CUDA_FUSE_DEC` | `0` | `1` runs the native CUDA Engram gate; `0` uses Triton `_engram_gate` (default after the Spark A/B measured the native gate 1.4-3.1% slower prefill, 1.5-15% slower decode/multi; bit-exact when enabled) |

The CUDA source was **not compiled on the authoring Pi** (no nvcc/GPU). Host `zig build test`
passes; Spark validation compiled it, fixed the native gate to be bit-for-bit identical to Triton
(1e-6 clamp, FMA/reduction order), and measured it slower than Triton on the pair, so
`CUDA_FUSE_DEC` now defaults to `0` (opt-in native kernel).

## Verification done on the Pi

- The complete `zig/patches/0001`–`0088` series applies cleanly to a fresh `fbbc971` checkout.
- Host `zig build test` passes (`23/23 steps succeeded; 483/483 tests passed`).
- Recipe tests pass: `scripts/test_scripts.py` (35 tests, including validation/forwarding of the
  new knobs) and `tools/test_pool_settings.py` (2 tests, including raw `TF_DS_*` export mapping),
  plus `bash -n` and `py_compile`; `scripts/test_ablit_stock_dtypes.py` needs torch in the serving
  image and was not run on the Pi.

## Rollback

- Runtime: `ENGRAM_WKV_FP8=0` (already the default) keeps the BF16 Engram `wkv` path;
  `CUDA_FUSE_DEC=0` (now the default) keeps the Engram gate on Triton; `CUDA_FUSE_DEC=1` opts into the bit-exact native CUDA gate.
- Branch: `0086` and `0087` are always-on correctness fixes; to roll back the image, remove the
  relevant patch file(s) from `zig/patches/` and rebuild (never edit the engine checkout inside the
  image).
