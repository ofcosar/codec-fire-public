#!/usr/bin/env bash
# Build tools/vvc/build/vvc_dump: VVdeC v3.3.0 (pinned commit) + codec-fire patch.
# Works on Ubuntu / Colab. Needs git, cmake, g++ (Colab has them). About 40 s on 4 cores.
#
#   bash tools/vvc/build.sh             # builds into tools/vvc/build/
#   BUILD_DIR=/content/vvcbuild bash tools/vvc/build.sh
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${BUILD_DIR:-$HERE/build}"
REPO="https://github.com/fraunhoferhhi/vvdec.git"
TAG="v3.3.0"
COMMIT="fa9cc9ddea5fa714641cc24b5904b69512f7e218"
PATCH="$HERE/vvdec-${TAG}-codecfire.patch"
JOBS="${JOBS:-$(nproc 2>/dev/null || echo 2)}"

mkdir -p "$BUILD_DIR"
SRC="$BUILD_DIR/vvdec"

if [ ! -d "$SRC/.git" ]; then
  git -c advice.detachedHead=false clone --quiet --branch "$TAG" --depth 1 "$REPO" "$SRC"
fi
actual="$(git -C "$SRC" rev-parse HEAD)"
if [ "$actual" != "$COMMIT" ]; then
  echo "vvdec checkout is $actual, expected $COMMIT ($TAG)" >&2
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
cp "$HERE/vvc_dump.cpp" "$SRC/source/App/vvc_dump/vvc_dump.cpp"

cmake -S "$SRC" -B "$SRC/cbuild" -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
  -DVVDEC_ENABLE_LINK_TIME_OPT=OFF -DVVDEC_INSTALL_VVDECAPP=OFF > "$BUILD_DIR/cmake.log"
cmake --build "$SRC/cbuild" --target vvc_dump -j "$JOBS" > "$BUILD_DIR/make.log"

bin="$(find "$SRC/bin" "$SRC/cbuild" -type f -name vvc_dump -perm -u+x 2>/dev/null | head -1)"
[ -n "$bin" ] || { echo "vvc_dump binary not found after the build" >&2; exit 1; }
cp "$bin" "$BUILD_DIR/vvc_dump"
echo "built $BUILD_DIR/vvc_dump"
