#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE="${WHEEL_BUILDER_IMAGE:-exllamav3-wheel-builder:cu128-py313}"
CCACHE_VOL="${CCACHE_VOLUME:-exllamav3-wheel-ccache}"
MAX_JOBS="${MAX_JOBS:-8}"
CUDA_ARCH="${TORCH_CUDA_ARCH_LIST:-8.9}"
BUILD_TAG="${BUILD_TAG:-+cu128.torch2.11.0.sm89}"

docker build --platform linux/amd64 \
  -f "$REPO_ROOT/scripts/Dockerfile.wheel-builder" \
  -t "$IMAGE" \
  "$REPO_ROOT/scripts"

mkdir -p "$REPO_ROOT/dist"

docker run --rm \
  --platform linux/amd64 \
  -e MAX_JOBS="$MAX_JOBS" \
  -e BUILD_TARGET=cuda \
  -e TORCH_CUDA_ARCH_LIST="$CUDA_ARCH" \
  -e EXLLAMA_EXT_COMPRESS=require \
  -e BUILD_TAG="$BUILD_TAG" \
  -e HOST_UID="$(id -u)" \
  -e HOST_GID="$(id -g)" \
  -v "$REPO_ROOT:/src:ro" \
  -v "$REPO_ROOT/dist:/out" \
  -v "$CCACHE_VOL:/ccache" \
  "$IMAGE" bash -euo pipefail -c '
    rm -rf /work/src
    cp -a /src /work/src
    rm -rf /work/src/build /work/src/dist /work/src/*.egg-info
    cd /work/src
    export CCACHE_BASEDIR=/work/src
    python -m build -n --wheel \
      -C--build-option=egg_info \
      "-C--build-option=--tag-build=${BUILD_TAG}"
    WHEEL="$(ls -1 dist/*.whl | head -n 1)"
    cp -f "$WHEEL" /out/
    chown "${HOST_UID}:${HOST_GID}" "/out/$(basename "$WHEEL")"
    ccache -s
    echo "Built: /out/$(basename "$WHEEL")"
  '
