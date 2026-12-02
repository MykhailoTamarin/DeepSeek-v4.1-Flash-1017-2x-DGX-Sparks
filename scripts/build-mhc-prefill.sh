#!/bin/bash
# Build the reference mHC prefill cubin for the TensorFold port (staging only).
#
# This compiles zig/mhc_prefill.cu inside the engine image; it does not integrate the kernel into the engine.
# Run on the Spark head, not on the Raspberry Pi.
#
# Usage:
#   IMAGE=<engine image> OUT=<folder> scripts/build-mhc-prefill.sh
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
: "${IMAGE:?set IMAGE to the engine image (the one the ranks serve)}"
: "${OUT:?set OUT to the folder for mhc_prefill.cubin}"

mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)

if ! command -v docker >/dev/null; then
  echo "docker is required" >&2
  exit 2
fi

docker run --rm --network none \
  -v "$ROOT":/src:ro \
  -v "$OUT":/out \
  "$IMAGE" \
  nvcc -cubin -arch=sm_121 -o /out/mhc_prefill.cubin /src/zig/mhc_prefill.cu

echo "built: $OUT/mhc_prefill.cubin"
echo "Next: integrate it in the engine (stage 2); this branch is not an end-to-end performance branch yet."
