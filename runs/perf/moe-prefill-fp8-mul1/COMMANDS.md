# Commands — FP8 E4M3 MoE prefill, mul1 (`0075`)

Final code: `develop` with `zig/patches/0075-moe-prefill-fp8.patch` (the branch's `0076`; the candidate-mask-bits
`0075` was removed). Image `tensorfold-dsv41:exl3-tp2-35c3eeadf58b`, 64 engine patches + this one + 2 inputs.
Switch: default on; `TF_DS_MOE_PREFILL_FP8=0` disables. `.env` pins `1`; `.env.example` documents it.

## Host compile (branch reference, mul1)
ExLlamaV3 headers from the vLLM kit's `docker/cooperative/upstream/exllamav3.tar.gz` (the engine image has none),
mounted at the path `build-moe-prefill-fp8.sh` expects:

```
docker run --rm --network none -v "$PWD":/src:ro -v "$PWD/runs/perf/moe-prefill-fp8-mul1":/out \
  -v /tmp/opencode/exl3src/exllamav3/exllamav3/exllamav3_ext:/usr/local/lib/python3.12/dist-packages/exllamav3/exllamav3_ext:ro \
  -e EXL3_EXT=/usr/local/lib/python3.12/dist-packages/exllamav3/exllamav3_ext \
  tensorfold-dsv41:exl3-tp2-5f093eacf193 bash -lc '<nvcc -std=c++20 -O3 -gencode=arch=compute_121a,code=sm_121a ...>'
```
Result: 21 kernels, 0 spills, 126–128 registers, sm_121a (`ptxas.log`, `sass_stats.txt`).

## Engine build (patched tree)
```
git clone --depth 1 --branch deepseek-v41-zig https://github.com/bertholomus/TensorFold.git tf-engine-patched
for p in zig/patches/*.patch; do git apply "$p"; done     # 65 patches: 64 + 0075-moe-prefill-fp8
docker run --rm --network none -v "$PWD":/tf -w /tf --entrypoint /opt/zig/zig \
  tensorfold-dsv41:exl3-tp2-5f093eacf193 build -Dnvcc=/usr/local/cuda/bin/nvcc -Dsm=121 \
  -Doptimize=ReleaseFast --prefix /tf/zig-out -j"$(nproc)" install native
```

## Image and boots
```
PREPARE=1 ./start.sh restart                      # built 35c3eeadf58b (default on)
PREPARE=0 TF_DS_MOE_PREFILL_FP8=0 ./start.sh restart   # OFF for the A/B
```

## Measurements (one boot per side, unique salt, cold)
```
python3 -I tools/bench.py --model deepseek-v4.1-flash --suite prefill \
  --prefill-sizes 8192,32768,65536,131072 --reps 3 --salt "$SALT" --health --metrics \
  --out runs/perf/moe-prefill-fp8-mul1/prefill-<off|on>-v2.json
python3 -I tools/bench.py --model deepseek-v4.1-flash --suite decode,multi --streams 1,2,4 --reps 5 \
  --salt "$SALT" --out runs/perf/moe-prefill-fp8-mul1/decode-<off|on>-v2.json
python3 -I tools/bench.py --model deepseek-v4.1-flash --suite prefill --prefill-sizes 64,100,128 --reps 10 \
  --salt "$SALT" --out runs/perf/moe-prefill-fp8-mul1/ttft-<off|on>-v2.json
python3 -I tools/exact.py record --label off --out .../exact-off.json
python3 -I tools/exact.py record --label on --like .../exact-off.json --out .../exact-on.json
python3 -I tools/exact.py compare .../exact-off.json .../exact-on.json
```

## Quality (final default-on image)
```
MODEL=deepseek-v4.1-flash python3 tools/validate.py
MODEL=deepseek-v4.1-flash python3 tools/toolcheck.py
MODEL=deepseek-v4.1-flash python3 tools/needle.py
```
Result: validate all passed, toolcheck OK, needle 194,871 tok CORRECT (74.6 s).

## KV / memory
Boot log of each side (`docker logs dsv41-1017-exl3-tf | grep -E "KV caches|arena|pool .*positions"`):
OFF and ON both `KV caches: 1901 MiB display / 0 host`, `pool 2236416`, `arena 3053 MiB`. `free -h` after the
benches: OFF 9.4/10.0 GiB available, ON 9.3/10.0 GiB. The FP8 scratch is ~0.1 GiB steady state.
