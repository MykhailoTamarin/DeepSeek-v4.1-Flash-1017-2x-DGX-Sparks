#!/bin/bash
# The lean arm of docs/perf/moe-fp8-tuning.md: cold prefill 8K..128K, decode/multi, short TTFT (quality gates run on
# the full arms). Usage: run_quick.sh <arm name> <salt>.
set -uo pipefail
ARM=${1:?arm}
SALT=${2:?salt}
D=runs/perf/moe-fp8-weight-reuse/$ARM
mkdir -p "$D"
export PORT=8888 MODEL=deepseek-v4.1-flash
echo "arm=$ARM salt=$SALT start=$(date -Is)"
{ echo "== image =="; docker ps --format '{{.Names}} {{.Image}} {{.Status}}' | head -2;
  echo "== health =="; curl -s -m 5 localhost:8888/health | head -c 300; echo;
  echo "== head clock =="; nvidia-smi --query-gpu=clocks.sm,clocks.mem --format=csv,noheader;
  echo "== worker clock =="; ssh ASUS-Ascent-GX10 'nvidia-smi --query-gpu=clocks.sm,clocks.mem --format=csv,noheader';
  echo "== head free =="; free -h | head -2; echo "== head df =="; df -h ~ | tail -1;
  echo "== worker =="; ssh ASUS-Ascent-GX10 'free -h | head -2; df -h ~ | tail -1';
  echo "== container switches =="; docker exec dsv41-1017-exl3-tf sh -c 'env | grep -E "TF_DS_MOE_FP8_TUNE|TF_DS_MOE_PREFILL_FP8" | sort';
  echo "== boot lines =="; docker logs dsv41-1017-exl3-tf 2>&1 | grep -E 'KV caches|pool |loaded in|moe fp8 tune' | tail -6;
} > "$D/boot.txt" 2>&1
python3 -I tools/bench.py --suite prefill --prefill-sizes 8192,32768,65536,131072 --reps 3 \
  --salt "$SALT" --health --metrics --out "$D/prefill.json" 2>&1 | tee "$D/prefill.log"
python3 -I tools/bench.py --suite decode,multi --decode-tokens 256 --streams 1,2,4 --reps 5 \
  --salt "$SALT-dm" --out "$D/decode.json" 2>&1 | tee "$D/decode.log"
python3 -I tools/bench.py --suite prefill --prefill-sizes 64,100,128 --reps 10 \
  --salt "$SALT-ttft" --out "$D/ttft.json" 2>&1 | tee "$D/ttft.log"
{ echo "== head free after =="; free -h | head -2; echo "== worker free after =="; ssh ASUS-Ascent-GX10 'free -h | head -2'; } > "$D/after.txt" 2>&1
docker logs dsv41-1017-exl3-tf > "$D/rank0.log" 2>&1
ssh ASUS-Ascent-GX10 docker logs dsv41-1017-exl3-tf > "$D/rank1.log" 2>&1
echo "rank0 errors: $(grep -icE 'memguard kill|memguard:|pair-broken|stalled|out of memory|oom-kill' "$D/rank0.log")" > "$D/errors.txt"
echo "rank1 errors: $(grep -icE 'memguard kill|memguard:|pair-broken|stalled|out of memory|oom-kill' "$D/rank1.log")" >> "$D/errors.txt"
echo "arm=$ARM done=$(date -Is)"
