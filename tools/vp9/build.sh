#!/usr/bin/env bash
# Build tools/vp9/build/vp9_dump: libvpx v1.17.0 (pinned commit) + codec-fire patch.
# Works on Ubuntu / Colab. Needs git, make, gcc; nasm or yasm makes decoding faster (optional).
#
#   bash tools/vp9/build.sh             # builds into tools/vp9/build/
#   BUILD_DIR=/content/vp9build bash tools/vp9/build.sh
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${BUILD_DIR:-$HERE/build}"
REPO="https://github.com/webmproject/libvpx.git"
TAG="v1.17.0"
COMMIT="6df3ec34557879fff673706f4a1d9fbd0f3a6f0e"
PATCH="$HERE/libvpx-${TAG}-codecfire.patch"
JOBS="${JOBS:-$(nproc 2>/dev/null || echo 2)}"

mkdir -p "$BUILD_DIR"
SRC="$BUILD_DIR/libvpx"

if [ ! -d "$SRC/.git" ]; then
  git -c advice.detachedHead=false clone --quiet --branch "$TAG" --depth 1 "$REPO" "$SRC"
fi
actual="$(git -C "$SRC" rev-parse HEAD)"
if [ "$actual" != "$COMMIT" ]; then
  echo "libvpx checkout is $actual, expected $COMMIT ($TAG)" >&2
  exit 1
fi

if git -C "$SRC" apply --check "$PATCH" 2>/dev/null; then
  git -C "$SRC" apply "$PATCH"
elif git -C "$SRC" apply --reverse --check "$PATCH" 2>/dev/null; then
  echo "patch already applied"
else
  echo "patch does not apply cleanly to $SRC" >&2
  exit 1
fi

OUT="$SRC/obj"
mkdir -p "$OUT"
TARGET=()
command -v nasm >/dev/null 2>&1 || command -v yasm >/dev/null 2>&1 || TARGET=(--target=generic-gnu)
if [ ! -f "$OUT/libvpx.a" ] || [ "$PATCH" -nt "$OUT/libvpx.a" ]; then
  (cd "$OUT" && "$SRC/configure" "${TARGET[@]}" --disable-vp8 --disable-vp9-encoder \
     --enable-vp9-decoder --disable-examples --disable-tools --disable-docs \
     --disable-unit-tests --disable-shared --enable-static > "$BUILD_DIR/configure.log" 2>&1)
  make -C "$OUT" -j "$JOBS" libvpx.a > "$BUILD_DIR/make.log" 2>&1
fi

gcc -O2 -std=gnu99 -Wall -Wno-unused-function -Werror=format \
  -I"$SRC" -I"$OUT" "$HERE/vp9_dump.c" "$OUT/libvpx.a" -lm -lpthread \
  -o "$BUILD_DIR/vp9_dump"

echo "built $BUILD_DIR/vp9_dump"
