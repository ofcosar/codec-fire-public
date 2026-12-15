#!/usr/bin/env bash
# Build tools/hevc/hevc_dump: libde265 v1.1.3 (pinned commit) + codec-fire patch.
# Works on Ubuntu / Colab. Needs git, cmake, g++ (Colab has them).
#
#   bash tools/hevc/build.sh            # builds into tools/hevc/build/
#   BUILD_DIR=/content/hevcbuild bash tools/hevc/build.sh
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${BUILD_DIR:-$HERE/build}"
LIBDE265_REPO="https://github.com/strukturag/libde265.git"
LIBDE265_TAG="v1.1.3"
LIBDE265_COMMIT="ba62bf4cfb3242f3bf0a45617ff09e35236e4d82"
JOBS="${JOBS:-$(nproc 2>/dev/null || echo 2)}"

mkdir -p "$BUILD_DIR"
SRC="$BUILD_DIR/libde265"

if [ ! -d "$SRC/.git" ]; then
  git -c advice.detachedHead=false clone --quiet --branch "$LIBDE265_TAG" --depth 1 "$LIBDE265_REPO" "$SRC"
fi
actual="$(git -C "$SRC" rev-parse HEAD)"
if [ "$actual" != "$LIBDE265_COMMIT" ]; then
  echo "libde265 checkout is $actual, expected $LIBDE265_COMMIT ($LIBDE265_TAG)" >&2
  exit 1
fi

# apply the patch once (idempotent)
if git -C "$SRC" apply --check "$HERE/libde265-v1.1.3-codecfire.patch" 2>/dev/null; then
  git -C "$SRC" apply "$HERE/libde265-v1.1.3-codecfire.patch"
elif git -C "$SRC" apply --reverse --check "$HERE/libde265-v1.1.3-codecfire.patch" 2>/dev/null; then
  echo "patch already applied"
else
  echo "patch does not apply cleanly to $SRC" >&2
  exit 1
fi

cmake -S "$SRC" -B "$SRC/build" -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=OFF -DENABLE_SDL=OFF -DENABLE_DECODER=OFF -DENABLE_ENCODER=OFF \
  > "$BUILD_DIR/cmake.log"
cmake --build "$SRC/build" --target de265 -j "$JOBS" > "$BUILD_DIR/make.log"

g++ -O2 -std=c++17 -Wall -Werror=format -DHAVE_CONFIG_H \
  -I"$SRC" -I"$SRC/build" -I"$SRC/build/libde265" -I"$SRC/libde265" \
  "$HERE/hevc_dump.cc" "$SRC/build/libde265/libde265.a" -lpthread \
  -o "$BUILD_DIR/hevc_dump"

echo "built $BUILD_DIR/hevc_dump"
"$BUILD_DIR/hevc_dump" 2>&1 | head -1 || true
