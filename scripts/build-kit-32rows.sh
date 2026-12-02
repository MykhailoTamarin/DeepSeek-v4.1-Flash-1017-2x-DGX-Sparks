#!/bin/bash
# Build the 17..32-row kernel-kit variants for ROUND_ROWS=32 on the head Spark.
#
# The published kit (KIT_REF abe07c7) has Triton variants only through 16 rows. This script clones the engine at
# TF_REF, applies this recipe's zig/patches in order, and runs the engine's tools/dsv41-zig/build_kit.sh (0017) with
# BASE_KIT + EXTRA_ROWS=32. The result is a new kit folder; copy its kit/ over the cached kit and keep its MANIFEST,
# or point TF_DS_KIT at it. Run this on the head, not on the Raspberry Pi.
#
# Usage:
#   IMAGE=<engine image> BASE_KIT=<published kit folder> OUT=<new kit folder> \
#     scripts/build-kit-32rows.sh
#
# Optional: MANIFEST=<published kit MANIFEST> TF_REPO=<engine repo> TF_REF=<engine commit>
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
: "${IMAGE:?set IMAGE to the engine image (the one the ranks serve)}"
: "${BASE_KIT:?set BASE_KIT to the published kit folder (contains aot/, MANIFEST, rope-*.f32, engram.json)}"
: "${OUT:?set OUT to the new kit folder}"

TF_REPO="${TF_REPO:-https://github.com/bertholomus/TensorFold.git}"
TF_REF="${TF_REF:-fbbc97132cd004237d9887b8d3185896efaedc5c}"
MANIFEST="${MANIFEST:-}"

if [[ ! -d "$BASE_KIT" ]]; then
  echo "BASE_KIT is not a folder: $BASE_KIT" >&2
  exit 2
fi
if [[ -e "$OUT" ]]; then
  echo "OUT already exists: $OUT (pick a new folder)" >&2
  exit 2
fi
if ! command -v git >/dev/null || ! command -v docker >/dev/null; then
  echo "git and docker are required" >&2
  exit 2
fi

WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT

echo "engine: $TF_REPO @ ${TF_REF:0:8}"
git init -q "$WORK/engine"
git -C "$WORK/engine" remote add origin "$TF_REPO"
git -C "$WORK/engine" fetch -q --depth 1 origin "$TF_REF"
git -C "$WORK/engine" checkout -q --detach FETCH_HEAD
[[ "$(git -C "$WORK/engine" rev-parse HEAD)" == "$TF_REF" ]] || {
  echo "engine checkout is not TF_REF ${TF_REF:0:8}" >&2
  exit 2
}

echo "applying recipe patches"
for p in "$ROOT"/zig/patches/*.patch; do
  echo "  $(basename "$p")"
  git -C "$WORK/engine" apply --whitespace=nowarn "$p"
done

if [[ ! -x "$WORK/engine/tools/dsv41-zig/build_kit.sh" ]]; then
  echo "the engine checkout has no tools/dsv41-zig/build_kit.sh: does the patch series include 0017?" >&2
  exit 2
fi

echo "building 17..32-row variants into $OUT"
BASE_KIT="$BASE_KIT" \
EXTRA_ROWS=32 \
MANIFEST="$MANIFEST" \
IMAGE="$IMAGE" \
  "$WORK/engine/tools/dsv41-zig/build_kit.sh" "$OUT"

cat <<EOF

Built: $OUT
Next:
  1. Keep a copy of the published kit first.
  2. Replace the cached kit's kit/ with $OUT/kit (or point TF_DS_KIT at $OUT/kit on both ranks).
  3. If you replace the cached kit, keep the new MANIFEST; scripts/prepare.sh checks it.
  4. Boot with ROUND_ROWS=32 and run the perf/decode-kit-32rows test plan.
EOF
