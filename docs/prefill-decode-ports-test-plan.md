# Spark validation checklist — prefill/decode backports `0086`–`0088`

Branch: `perf/ds41-prefill-decode-ports` (from `develop-1214` at `e6cdc26`).
Model: `Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw` with `ENGRAM_PACKED=1`, `ENGRAM_AIO=0`,
production FP8 MoE/dense on, and `ENGRAM_WKV_FP8=1` by default.

The native CUDA Engram gate (`tf_ds_engram_gate`) and `CUDA_FUSE_DEC` knob were evaluated during
Spark validation: the kernel was bit-exact against Triton but 1.4–3.1% slower on cold prefill and
slower on multi-stream decode, so they were removed. The kit's Triton `_engram_gate` remains.

## 0. What is tested

| Patch | What it changes | Switch | Default |
| --- | --- | --- | --- |
| `0086-server-tool-choice-none-keep-prompt-tools.patch` | `tool_choice: "none"` keeps offered tools in the rendered prompt (warm prefix cache) while hiding tools from the reply; `/tokenize` and Anthropic `countTokens` use rendered tools | none | on |
| `0087-dsv41-dsml-orphan-param-recovery.patch` | DSML whole/streaming parsers skip self-aborted orphan parameter openers and hold/reject orphan-only invokes; `nextParamOrOrphan` waits when no opener is visible and `limit == null`; `lane_host` test counter fix | none | on |
| `0088-dsv41-engram-fp8.patch` | FP8 E4M3 + per-row FP32 scale `.engram.wkv` weights: load-time quantizer, streaming decode (`R <= 16`), QMMA.16832 prefill (`R > 16`) | `ENGRAM_WKV_FP8` → `TF_DS_ENGRAM_WKV_FP8` | `1` (`0` keeps BF16 cuBLAS) |

`ENGRAM_WKV_FP8=1` is lossy (source PR cos ~0.9996) but validated on prose/coding tasks with no
observed regression; cold prefill was +1.3–2.1% faster vs BF16.

## 1. Preflight and build

```bash
cd /home/administrator/DeepSeek-v4.1-Flash-2x-DGX-Sparks   # on Spark head
git fetch origin
git status -sb
git log --oneline -3
docker ps --format '{{.Names}} {{.Image}} {{.Status}}'
free -h | head -2
df -h ~ | tail -1
ls zig/patches/*.patch | wc -l
DRY_RUN=1 ./start.sh | tail -40
```

```bash
# Build + copy to worker + start both ranks (detached, log saved)
setsid nohup ./start.sh restart > runs/prefill-decode-ports/build-start.log 2>&1 < /dev/null &
curl -sS http://127.0.0.1:8888/health
```

Host tests on a fresh `fbbc971` checkout with `zig/patches/*.patch` applied in filename order
(inside the serving image, CPU-only, no `--gpus`):

```bash
zig build test --summary all 2>&1 | tee runs/prefill-decode-ports/host-tests-final.log
```

Expected: `23/23 steps succeeded; 652/652 tests passed`.

## 2. Start and correctness gates

```bash
docker logs dsv41-1017-exl3-tf > runs/prefill-decode-ports/rank0-start.log 2>&1
ssh administrator@10.100.96.2 docker logs dsv41-1017-exl3-tf > runs/prefill-decode-ports/rank1-start.log 2>&1
grep -iE 'engram wkv: quantized|Engram tables|self-check|DISABLED|memguard|stall|pair-broken' \
  runs/prefill-decode-ports/rank{0,1}-start.log
python3 tools/smoke.py --json runs/prefill-decode-ports/smoke-new.json | tee runs/prefill-decode-ports/smoke-new.txt
python3 tools/validate.py http://127.0.0.1:8888 --model DeepSeek-V4.1-Flash-1214 \
  --save runs/prefill-decode-ports/validate-new.json | tee runs/prefill-decode-ports/validate-new.txt
python3 tools/toolcheck.py | tee runs/prefill-decode-ports/toolcheck-new.txt
python3 tools/needle.py | tee runs/prefill-decode-ports/needle-new.txt
```

Expected:
- both ranks show `engram wkv: quantized to FP8 E4M3 + per-row FP32 scale on upload` for layers 1
  and 14, packed Engram tables attached, no `DISABLED`/memguard/stall/pair-broken;
- smoke/validate/toolcheck/needle pass.

### `tool_choice: none` and streaming checks

- `tool_choice: "none"` with tools returns text, no `tool_calls`, and prompt token count equal to
  `auto`; repeat `none` reports `cached_tokens > 0`; `/tokenize` and Anthropic `count_tokens` agree
  between `none` and `auto`.
- Streamed tool call (`stream: true` with tools) completes with `finish_reason: "tool_calls"` and
  valid arguments; server stays up.

### FP8 Engram prose/coding evaluation

Use the 25-task non-thinking suite plus a thinking-on subset, comparing `ENGRAM_WKV_FP8=0` vs `1`
with production FP8 MoE/dense on. Expected on the validated pair:
- 16/16 coding, 23/25 total, 7/9 prose both arms; thinking-on 10/10 both arms;
- no regression from FP8 Engram; some prose wording/output variation is expected.

## 3. Performance and memory

Before every prefill/decode benchmark command, size, or repetition wait for both Sparks' GPU
temperatures to fall to <=60 C (or the user's threshold); record temperatures/waits. This applies to
all prefill/decode benchmark tools (`tools/bench.py --suite prefill|decode|multi`, custom scripts),
not to correctness checks like `needle.py`/`exact.py`. `tools/sparkdash_bench.py` has this built-in
(`--max-temp-c 60`) and reproduces the sparkDash decode/prefill cells used for the README numbers
(`--suite all`, 5 decode reps/cell, prefill 4K-256K with warmups/overhead calibration); use it when
refreshing README tables. For quick engine A/Bs use `tools/bench.py` with a fresh cold salt per arm
(prompt cache persists across restarts).


Cold prefill (fresh salt to avoid persisted prompt cache):

```bash
python3 -I tools/bench.py --suite prefill --prefill-sizes 8k,32k,64k,128k --reps 3 \
  --salt <fresh> --out runs/prefill-decode-ports/bench-fp8engram.json --label fp8engram
python3 -I tools/bench.py --suite decode,multi --streams 1,2,4 --reps 3 \
  --out runs/prefill-decode-ports/decode-fp8engram.json --label fp8engram
python3 -I tools/bench.py --compare runs/prefill-decode-ports/bench-base.json \
  runs/prefill-decode-ports/bench-fp8engram.json
```

Expected on the validated pair: cold prefill +1.3–2.1% tok/s, TTFT −1.3 to −2.0%; single decode
~+2.8%; multi-stream mixed; 0 errors. Check `free -h` / `MemAvailable` on both Sparks and logs for
`memguard`, `stall`, `pair-broken`, `DISABLED`, NCCL timeout, OOM/swap.

## 4. Final state

- Keep the old pre-branch image on both Sparks for rollback.
- Leave the final image started unless the task says otherwise.
- Save all artifacts under `runs/prefill-decode-ports/`; never delete checkpoints, weights, Engram
  shards, caches, images, worktrees, or prior receipts.
