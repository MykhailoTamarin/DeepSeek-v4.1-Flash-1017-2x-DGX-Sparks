#!/bin/bash
# Host-compile the reference FP8 E4M3 MoE prefill kernels (no torch) for ptxas resource checks.
# This is a staging check for the TensorFold port; it does not integrate the kernel into the engine.
# Run on the Spark head, not on the Raspberry Pi.
#
# Usage:
#   IMAGE=<engine image> OUT=<folder> scripts/build-moe-prefill-fp8.sh
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
: "${IMAGE:?set IMAGE to the engine image (the one the ranks serve)}"
: "${OUT:?set OUT to the folder for the host compile}"

mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)

if ! command -v docker >/dev/null; then
  echo "docker is required" >&2
  exit 2
fi

docker run --rm --network none \
  -v "$ROOT":/src:ro \
  -v "$OUT":/out \
  -e EXL3_EXT=/usr/local/lib/python3.12/dist-packages/exllamav3/exllamav3_ext \
  "$IMAGE" \
  bash -lc '
    set -euo pipefail
    nvcc -std=c++20 -O3 -gencode=arch=compute_121a,code=sm_121a -Xptxas -v -diag-suppress 20012 \
      -I/src/zig/reference/moe_prefill -I"$EXL3_EXT" -I"$EXL3_EXT/quant" \
      -c /src/zig/reference/moe_prefill/host_compile.cu -o /out/host_compile.o > /out/ptxas.log 2>&1
    cuobjdump -sass /out/host_compile.o > /out/host_compile.sass
    python3 /src/zig/reference/moe_prefill/sass_stats.py /out/ptxas.log /out/host_compile.sass | tee /out/sass_stats.txt
  '

echo "built: $OUT/host_compile.o"
echo "ptxas: $OUT/ptxas.log; sass: $OUT/host_compile.sass; stats: $OUT/sass_stats.txt"
echo "Next: run the reference GPU harness (tc/ref arms) on our pack; the stock arm is vLLM-specific."
