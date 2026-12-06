#!/bin/bash
# One Phase 3 arm (next-levers): decode depth policy. Assumes the serve is already booted with the arm's env.
# Usage: run_arm.sh <arm> <salt> [gates]
set -uo pipefail
ARM=${1:?arm}; SALT=${2:?salt}; GATES=${3:-}
D=runs/perf/next-levers/phase-3/$ARM
mkdir -p "$D"
export PORT=8888 MODEL=deepseek-v4.1-flash
echo "arm=$ARM salt=$SALT start=$(date -Is)"

{ echo "== image =="; docker ps --format '{{.Names}} {{.Image}} {{.Status}}' | head -1
  ssh ASUS-Ascent-GX10 "docker ps --format '{{.Names}} {{.Image}} {{.Status}}'" 2>&1 | head -1
  echo "== health =="; curl -s -m 5 localhost:8888/health | head -c 220; echo
  echo "== head clock =="; nvidia-smi --query-gpu=clocks.sm,clocks.mem --format=csv,noheader
  echo "== worker clock =="; ssh ASUS-Ascent-GX10 'nvidia-smi --query-gpu=clocks.sm,clocks.mem --format=csv,noheader'
  echo "== head free =="; free -h | head -2
  echo "== container switches =="; docker exec dsv41-1017-exl3-tf sh -c 'env | grep -E "TF_DS_FIX_K|TF_DS_ROUND_MS|TF_DS_MOE_PREFILL_FP8|TF_DS_PROMPT_WINDOW_ROWS|TF_FILL" | sort'
  echo "== boot lines =="; docker logs dsv41-1017-exl3-tf 2>&1 | grep -E 'KV caches|pool |loaded in|the ranks agreed|moe prefill fp8 self-check ok' | tail -8
} > "$D/boot.txt" 2>&1

curl -s localhost:8888/metrics | grep -E 'mtp_drafted_total|mtp_accepted_total|decode_rounds_total' > "$D/metrics-before.txt"
python3 -I tools/bench.py --suite decode,multi --decode-tokens 256 --streams 1,2,4 --reps 5 \
  --salt "$SALT-dm" --out "$D/decode.json" 2>&1 | tee "$D/decode.log"
python3 -I tools/bench.py --suite prefill --prefill-sizes 64,100,128 --reps 10 \
  --salt "$SALT-ttft" --out "$D/ttft.json" 2>&1 | tee "$D/ttft.log"
curl -s localhost:8888/metrics | grep -E 'mtp_drafted_total|mtp_accepted_total|decode_rounds_total' > "$D/metrics-after.txt"

if [ -n "$GATES" ]; then
  python3 tools/toolcheck.py > "$D/toolcheck.log" 2>&1; echo "toolcheck exit $?" | tee -a "$D/toolcheck.log"
  python3 tools/validate.py --model deepseek-v4.1-flash > "$D/validate.log" 2>&1; echo "validate exit $?" | tee -a "$D/validate.log"
  python3 -I tools/bench.py --suite needle --needle-sizes 131072 --depths 0.6 --reps 1 \
    --salt "$SALT-needle" --out "$D/needle.json" 2>&1 | tee "$D/needle.log"
fi

{ echo "== head free after =="; free -h | head -2; echo "== worker free after =="; ssh ASUS-Ascent-GX10 'free -h | head -2'; } > "$D/after.txt" 2>&1
docker logs dsv41-1017-exl3-tf > "$D/rank0.log" 2>&1
ssh ASUS-Ascent-GX10 docker logs dsv41-1017-exl3-tf > "$D/rank1.log" 2>&1
echo "rank0 errors: $(grep -icE 'memguard kill|memguard:|pair-broken|stalled|out of memory|oom-kill' "$D/rank0.log")" > "$D/errors.txt"
echo "rank1 errors: $(grep -icE 'memguard kill|memguard:|pair-broken|stalled|out of memory|oom-kill' "$D/rank1.log")" >> "$D/errors.txt"
echo "arm=$ARM done=$(date -Is)"
