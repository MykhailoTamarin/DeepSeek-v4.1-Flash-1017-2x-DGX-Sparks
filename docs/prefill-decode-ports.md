# Prefill/decode backports (`0086`–`0088`)

Branch: `perf/ds41-prefill-decode-ports` (from `develop-1214` at `e6cdc26`).
This branch ports the previously recommended prefill/decode work from TensorFold `main` onto the
`develop-1214` engine lineage (`fbbc971` + `zig/patches/0001`–`0085`). The engine patches are
`zig/patches/0086-server-tool-choice-none-keep-prompt-tools.patch`,
`zig/patches/0087-dsv41-dsml-orphan-param-recovery.patch` and
`zig/patches/0088-dsv41-engram-fp8.patch`; all three apply cleanly on a fresh `fbbc971` checkout in
filename order.

The original Spark testing checklist is kept in
[`prefill-decode-ports-test-plan.md`](prefill-decode-ports-test-plan.md) with a final-cleanup note;
the agent prompt is [`../AGENT.md`](../AGENT.md).

## Scope and non-goals

- **Ported:** PR #277 (tool_choice none keeps prompt tools), PR #262's DSML parser/streaming
  recovery for aborted orphan parameter openers (plus the live streaming wait fix), and PR #263's
  FP8 Engram `wkv` kernels.
- **Evaluated and removed:** the native CUDA Engram gate (`tf_ds_engram_gate`) was built and proven
  bit-exact against Triton on the Spark pair, but measured 1.4–3.1% slower cold prefill and slower
  multi-stream decode; the Triton `_engram_gate` path stays and the native gate/`CUDA_FUSE_DEC` knob
  are removed from the branch.
- **Not ported:** PR #262's kernel optimizations (`router_gemv`, `x3ld_epi`, `top_k` Markov) and
  PR #263's `x3seg.rot_in` / `router_group_rot`; those kernels do not exist in the
  develop-1214 kit/Triton engine. PR #257's selective experiments are not implemented here.
- The existing `0075` (FP8 MoE prefill), `0079` (FP8 dense MLA projections), `0073` (long-context
  prefill) and `0084` (Engram dedup + strided indexer split) patches are kept; they are not
  replaced.

## 0086 — `tool_choice: none` keeps prompt tools (PR #277)

`tool_specs.active` still hides tools from the reply when `tool_choice` is `"none"` (or Anthropic's
`{"type": "none"}`), but `tool_specs.rendered` keeps the offered tools in the rendered prompt so a
session that toggles between `auto` and `none` keeps the same prefix cache. `chat.Input` gains
`prompt_tools` and `renderedTools()`; `openai.zig` sets `prompt_tools` on a disabling choice;
prompt rendering, system-prefix length, `tools_json`, prompt byte estimation, `/tokenize` and
Anthropic `countTokens` use the rendered tools. Host test covers `active` vs `rendered` for both
OpenAI and Anthropic spellings. No switch; always on.

## 0087 — DSML orphan parameter recovery (PR #262) + test counter fix

`tool_parse.zig` recognises self-aborted orphan parameter openers such as
`<｜DSML｜ parameter name<|/dev/null>` (no `="`): the whole parser skips them when valid parameters
follow and rejects an invoke whose only opener is an orphan; the streaming parser in
`tool_stream.zig` skips them and holds an orphan-only invoke until the whole-reply parse decides.
`nextParamOrOrphan` waits for more text when no parameter opener is visible yet while the invoke
closer is unknown (fixing a null-unwrap panic on live streamed tool calls). Both DSML spellings are
covered in `tool_parse_test.zig` and `tool_stream.zig`.

The patch also carries a test-only fix in `lane_host.zig`: the prefill-interleave slice test
records `w.host.core.steps` instead of the fake backend's `w.target.rounds`, keeping the host suite
deterministic. No switch; always on.

## 0088 — FP8 Engram `wkv` (PR #263 / main `0114`)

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
- **Pipeline wiring**: `ops.engramFp8Gemm`, `prompt.zig` scratch `engram_xq/xs`,
  grouped/`mmRows`/`groupedRotated` FP8 branches, `dedupProjectSafe` and `linearBytes` skip FP8
  linears, `round.zig` prefetch skip, `build/cuda.zig` + `src/cuda/kernels.zig` embed the
  `engram_fp8` fatbin. The Engram gate remains the kit's Triton `_engram_gate`.

Switch and default (recipe setting forwards to both ranks):

| Recipe setting | Engine variable | Default | Meaning |
| --- | --- | --- | --- |
| `ENGRAM_WKV_FP8` | `TF_DS_ENGRAM_WKV_FP8` | `1` | `1` uses FP8 Engram `wkv` (lossy: source PR reports cos ~0.9996; Spark prose/coding eval showed no regression, cold prefill +1.3–2.1%, single decode +2.8%, multi-stream mixed); `0` keeps the existing BF16 cuBLAS plain path |

The CUDA source was compiled on the Spark pair; the final image is
`tensorfold-dsv41:exl3-tp2-08d56e64eded` (old image kept for rollback). Full receipts are under
`runs/prefill-decode-ports/` on the Spark head.

## Verification done on the Pi

- The complete `zig/patches/0001`–`0088` series applies cleanly to a fresh `fbbc971` checkout.
- Host `zig build test` passes (`23/23 steps succeeded; 652/652 tests passed` on the Spark).
- Recipe tests pass: `scripts/test_scripts.py` (35 tests, including validation/forwarding of
  `ENGRAM_WKV_FP8`) and `tools/test_pool_settings.py` (2 tests, including raw `TF_DS_*` export
  mapping), plus `bash -n` and `py_compile`; `scripts/test_ablit_stock_dtypes.py` needs torch in the
  serving image and was not run on the Pi.

## Rollback

- Runtime: `ENGRAM_WKV_FP8=0` returns the Engram `wkv` path to BF16 cuBLAS; the Engram gate is
  always Triton `_engram_gate`.
- Branch: `0086` and `0087` are always-on correctness fixes; to roll back the image, remove the
  relevant patch file(s) from `zig/patches/` and rebuild (never edit the engine checkout inside the
  image).
