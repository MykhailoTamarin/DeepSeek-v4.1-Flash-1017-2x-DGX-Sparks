#!/bin/bash
# The lean arm: cold prefill 8K..128K, decode/multi, short TTFT (no quality gates: those run on the full arms).
# Usage: run_quick.sh <arm name> <salt>.
set -uo pipefail
ARM=${1:?arm}
SALT=${2:?salt}
D=runs/perf/engram-dedup-prefetch/$ARM
mkdir -p "$D"
export PORT=8888 MODEL=deepseek-v4.1-flash
echo "arm=$ARM salt=$SALT start=$(date -Is)"
{ echo "== head clock =="; nvidia-smi --query-gpu=clocks.sm --format=csv 2>/dev/null; echo "== head free =="; free -h | head -2;
  echo "== head df =="; df -h ~ | tail -1;
  echo "== worker =="; ssh ASUS-Ascent-GX10 'nvidia-smi --query-gpu=clocks.sm --format=csv 2>/dev/null; free -h | head -2; df -h ~ | tail -1'; } > "$D/boot.txt" 2>&1
python3 -I tools/bench.py --suite prefill --prefill-sizes 8192,32768,65536,131072 --reps 3 \
  --salt "$SALT" --health --metrics --out "$D/prefill.json" 2>&1 | tee "$D/prefill.log"
python3 -I tools/bench.py --suite decode,multi --decode-tokens 256 --streams 1,2,4 --reps 5 \
  --salt "$SALT-dm" --out "$D/decode.json" 2>&1 | tee "$D/decode.log"
python3 -I tools/bench.py --suite prefill --prefill-sizes 64,100,128 --reps 10 \
  --salt "$SALT-ttft" --out "$D/ttft.json" 2>&1 | tee "$D/ttft.log"
{ echo "== head free after =="; free -h; echo "== worker free after =="; ssh ASUS-Ascent-GX10 'free -h | head -2'; } > "$D/after.txt" 2>&1
docker logs dsv41-1017-exl3-tf > "$D/rank0.log" 2>&1
ssh ASUS-Ascent-GX10 docker logs dsv41-1017-exl3-tf > "$D/rank1.log" 2>&1
echo "arm=$ARM done=$(date -Is)"
