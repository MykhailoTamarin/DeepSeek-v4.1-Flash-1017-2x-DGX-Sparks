#!/bin/bash
# One A/B arm of docs/perf/moe-fp8-tuning.md: cold prefill 8K..128K, decode/multi, short TTFT, then the quality
# gates. Usage: run_arm.sh <arm name> <salt>. Writes every raw JSON and log under runs/perf/moe-fp8-weight-reuse/<arm>/.
set -uo pipefail
ARM=${1:?arm}
SALT=${2:?salt}
D=runs/perf/moe-fp8-weight-reuse/$ARM
mkdir -p "$D"
export PORT=8888 MODEL=deepseek-v4.1-flash
echo "arm=$ARM salt=$SALT start=$(date -Is)"

# the boot's own numbers: image, clocks, memory, disk, the spill store's namespaces, the switches in the container
{ echo "== image =="; docker ps --format '{{.Names}} {{.Image}} {{.Status}}' | head -2;
  ssh ASUS-Ascent-GX10 "docker ps --format '{{.Names}} {{.Image}} {{.Status}}'" 2>&1 | head -1;
  echo "== health =="; curl -s -m 5 localhost:8888/health | head -c 300; echo;
  echo "== head clock =="; nvidia-smi --query-gpu=clocks.sm,clocks.mem --format=csv,noheader;
  echo "== worker clock =="; ssh ASUS-Ascent-GX10 'nvidia-smi --query-gpu=clocks.sm,clocks.mem --format=csv,noheader';
  echo "== head free =="; free -h; echo "== head df =="; df -h ~ | tail -1;
  echo "== worker =="; ssh ASUS-Ascent-GX10 'free -h | head -2; df -h ~ | tail -1';
  echo "== container switches =="; docker exec dsv41-1017-exl3-tf sh -c 'env | grep -E "TF_DS_MOE_FP8_TUNE|TF_DS_MOE_PREFILL_FP8|NCCL_(CROSS_NIC|MAX_NCHANNELS|BUFFSIZE|LL128_BUFFSIZE)" | sort';
  echo "== boot lines =="; docker logs dsv41-1017-exl3-tf 2>&1 | grep -E 'KV caches|pool |loaded in|the ranks agreed|moe prefill fp8 self-check ok|moe fp8 tune' | tail -10;
} > "$D/boot.txt" 2>&1

# 1. cold prefill, the A/B's measurement
python3 -I tools/bench.py --suite prefill --prefill-sizes 8192,32768,65536,131072 --reps 3 \
  --salt "$SALT" --health --metrics --out "$D/prefill.json" 2>&1 | tee "$D/prefill.log"

# 2. decode and multi-stream decode
python3 -I tools/bench.py --suite decode,multi --decode-tokens 256 --streams 1,2,4 --reps 5 \
  --salt "$SALT-dm" --out "$D/decode.json" 2>&1 | tee "$D/decode.log"

# 3. short-prompt TTFT
python3 -I tools/bench.py --suite prefill --prefill-sizes 64,100,128 --reps 10 \
  --salt "$SALT-ttft" --out "$D/ttft.json" 2>&1 | tee "$D/ttft.log"

# 4. quality gates
python3 tools/validate.py --model deepseek-v4.1-flash > "$D/validate.log" 2>&1; echo "validate exit $?" | tee -a "$D/validate.log"
python3 tools/toolcheck.py > "$D/toolcheck.log" 2>&1; echo "toolcheck exit $?" | tee -a "$D/toolcheck.log"
python3 -I tools/bench.py --suite needle --needle-sizes 131072 --depths 0.6 --reps 1 \
  --salt "$SALT-needle" --out "$D/needle.json" 2>&1 | tee "$D/needle.log"
python3 tools/exact.py record --out "$D/exact.json" --label "$ARM" --like runs/perf/moe-prefill-fp8-mul1/exact-on.json > "$D/exact.log" 2>&1; echo "exact exit $?" | tee -a "$D/exact.log"

# 5. the arm's aftermath: memory, the ranks' logs, the swap and error greps
{ echo "== head free after =="; free -h; echo "== worker free after =="; ssh ASUS-Ascent-GX10 'free -h | head -2'; } > "$D/after.txt" 2>&1
docker logs dsv41-1017-exl3-tf > "$D/rank0.log" 2>&1
ssh ASUS-Ascent-GX10 docker logs dsv41-1017-exl3-tf > "$D/rank1.log" 2>&1
grep -icE 'memguard kill|memguard:|pair-broken|stalled|out of memory|oom-kill' "$D/rank0.log" > "$D/errors.txt" 2>&1 || true
echo "rank1: $(grep -icE 'memguard kill|memguard:|pair-broken|stalled|out of memory|oom-kill' "$D/rank1.log")" >> "$D/errors.txt"
echo "arm=$ARM done=$(date -Is)"
