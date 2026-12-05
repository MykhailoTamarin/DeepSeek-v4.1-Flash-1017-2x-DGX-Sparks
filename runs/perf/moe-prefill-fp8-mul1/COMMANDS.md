# Commands — perf/moe-prefill-fp8-mul1

State: branch `perf/moe-prefill-fp8-mul1` @ `bc0d3eb`; `.env` `03ba0caf…`; `local.sh` `2da6768c…`.
Serve stopped (`./stop.sh`, both ranks) before the GPU work; restored at the end.

## Host compile (branch reference, mul1, FP8 kernels)
ExLlamaV3 headers from the vLLM kit's `docker/cooperative/upstream/exllamav3.tar.gz` (extracted to
/tmp/opencode/exl3src), mounted at the path the script expects:

```
docker run --rm --network none -v "$PWD":/src:ro -v "$PWD/runs/perf/moe-prefill-fp8-mul1":/out \
  -v /tmp/opencode/exl3src/exllamav3/exllamav3/exllamav3_ext:/usr/local/lib/python3.12/dist-packages/exllamav3/exllamav3_ext:ro \
  -e EXL3_EXT=/usr/local/lib/python3.12/dist-packages/exllamav3/exllamav3_ext \
  tensorfold-dsv41:exl3-tp2-5f093eacf193 bash -lc '<nvcc -std=c++20 -O3 -gencode=arch=compute_121a,code=sm_121a ...>'
```
Result: 21 kernels, 0 spills, 126–128 registers, sm_121a. `ptxas.log`, `sass_stats.txt`.

## Engine build (patched engine tree)
```
git clone --depth 1 --branch deepseek-v41-zig https://github.com/bertholomus/TensorFold.git tf-engine-patched
for p in zig/patches/*.patch; do git apply "$p"; done     # 65 shipped patches, then 0076
docker run --rm --network none -v "$PWD":/tf -w /tf --entrypoint /opt/zig/zig \
  tensorfold-dsv41:exl3-tp2-5f093eacf193 build -Dnvcc=/usr/local/cuda/bin/nvcc -Dsm=121 \
  -Doptimize=ReleaseFast --prefix /tf/zig-out -j"$(nproc)" install native
```

## Smoke boot (binaries bind-mounted over the live image, no rebuild)
`tensorfold-native` and `tf-dsv41-lanes` mounted over `/opt/tensorfold/...`; `TF_DS_MOE_PREFILL_FP8=1`
on both ranks for the ON boots; `_VERIFY=2`, `_PROFILE=1`, `_DEBUG=1` as needed.

## A/B (once per boot)
```
python3 -I tools/bench.py --model deepseek-v4.1-flash --suite prefill \
  --prefill-sizes 8192,32768,65536,131072 --reps 3 --salt "$SALT" --health --metrics \
  --out runs/perf/moe-prefill-fp8-mul1/prefill-<off|on>.json
python3 -I tools/bench.py --model deepseek-v4.1-flash --suite decode,multi --streams 1,2,4 --reps 5 \
  --salt "$SALT" --out runs/perf/moe-prefill-fp8-mul1/decode-<off|on>.json
python3 -I tools/bench.py --model deepseek-v4.1-flash --suite prefill --prefill-sizes 64,100,128 --reps 10 \
  --salt "$SALT" --out runs/perf/moe-prefill-fp8-mul1/ttft-<off|on>.json
python3 -I tools/exact.py record --out runs/perf/moe-prefill-fp8-mul1/exact-<off|on>.json ...
python3 -I tools/validate.py ...
python3 tools/toolcheck.py ...
python3 tools/needle.py ...
```
