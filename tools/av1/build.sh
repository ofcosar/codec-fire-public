#!/usr/bin/env bash
# Build tools/av1/build/av1_dump: libaom v3.15.3 (release tarball, SHA-256 checked)
# + codec-fire patch. Works on Ubuntu / Colab. Needs curl, cmake, gcc, g++ (Colab has them).
#
#   bash tools/av1/build.sh             # builds into tools/av1/build/
#   BUILD_DIR=/content/av1build bash tools/av1/build.sh
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${BUILD_DIR:-$HERE/build}"
VERSION="3.15.3"
URL="https://storage.googleapis.com/aom-releases/libaom-${VERSION}.tar.gz"
SHA256="12c01dc731ed7b5a999e28120b45bf58a002ba3435a4ba2cfbc1e084a27c9c04"
PATCH="$HERE/libaom-v${VERSION}-codecfire.patch"
JOBS="${JOBS:-$(nproc 2>/dev/null || echo 2)}"

mkdir -p "$BUILD_DIR"
TARBALL="$BUILD_DIR/libaom-${VERSION}.tar.gz"
SRC="$BUILD_DIR/libaom-${VERSION}"

if [ ! -f "$TARBALL" ]; then
  curl -sSfL -o "$TARBALL.part" "$URL"
  mv "$TARBALL.part" "$TARBALL"
fi
echo "$SHA256  $TARBALL" | sha256sum -c --quiet - || { echo "checksum mismatch for $TARBALL" >&2; exit 1; }

if [ ! -d "$SRC" ]; then
  tar -xzf "$TARBALL" -C "$BUILD_DIR"
fi

# apply the patch once (idempotent)
if patch -d "$SRC" -p1 --dry-run -s -f < "$PATCH" >/dev/null 2>&1; then
  patch -d "$SRC" -p1 -s < "$PATCH"
elif patch -d "$SRC" -p1 -R --dry-run -s -f < "$PATCH" >/dev/null 2>&1; then
  echo "patch already applied"
else
  echo "patch does not apply cleanly to $SRC" >&2
  exit 1
fi

# decoder only, no encoder, no assembly-free fallback needed (nasm is optional: without it
# libaom builds the C code paths, which only makes decoding slower)
AOM_TARGET=()
command -v nasm >/dev/null 2>&1 || command -v yasm >/dev/null 2>&1 || AOM_TARGET=(-DAOM_TARGET_CPU=generic)
cmake -S "$SRC" -B "$SRC/cbuild" -DCMAKE_BUILD_TYPE=Release \
  -DCONFIG_AV1_ENCODER=0 -DENABLE_TESTS=0 -DENABLE_EXAMPLES=0 -DENABLE_TOOLS=0 \
  -DENABLE_DOCS=0 -DBUILD_SHARED_LIBS=0 "${AOM_TARGET[@]}" > "$BUILD_DIR/cmake.log"
cmake --build "$SRC/cbuild" --target aom -j "$JOBS" > "$BUILD_DIR/make.log"

gcc -O2 -std=c99 -Wall -Wno-unused-function -Werror=format \
  -I"$SRC" -I"$SRC/cbuild" \
  "$HERE/av1_dump.c" "$SRC/cbuild/libaom.a" -lm -lpthread \
  -o "$BUILD_DIR/av1_dump"

echo "built $BUILD_DIR/av1_dump"
