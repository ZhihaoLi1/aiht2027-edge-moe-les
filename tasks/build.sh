#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: bash run_experimental.sh build [--clean] [--jobs N]
Configure and build tc-mb/llama.cpp-omni with Apple Silicon Metal (embedded shader library).
EOF
}

clean_build=0
jobs_count="$(sysctl -n hw.logicalcpu)"

while [ $# -gt 0 ]; do
  case "$1" in
    -h|--help)
      usage
      exit 0
      ;;
    --clean)
      clean_build=1
      shift
      ;;
    --jobs)
      if [ $# -lt 2 ] || [[ ! "$2" =~ ^[1-9][0-9]*$ ]]; then
        echo "ERROR: --jobs requires a positive integer" >&2
        exit 2
      fi
      jobs_count="$2"
      shift 2
      ;;
    *)
      echo "ERROR: unknown argument '$1'" >&2
      usage >&2
      exit 2
      ;;
  esac
done

REPO="${AIHT_ROOT}/third_party/llama.cpp-omni"
BUILD_DIR="${AIHT_ROOT}/build/llama.cpp-omni-metal"

if [ "${clean_build}" -eq 1 ] && [ -d "${BUILD_DIR}" ]; then
  echo "Cleaning existing build directory Note: use cmake --build --target clean"
  cmake --build "${BUILD_DIR}" --target clean || true
fi

cmake -S "${REPO}" -B "${BUILD_DIR}" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_METAL=ON \
  -DGGML_METAL_EMBED_LIBRARY=ON \
  -DLLAMA_BUILD_TESTS=ON \
  -DLLAMA_BUILD_TOOLS=ON \
  -DLLAMA_CURL=OFF

cmake --build "${BUILD_DIR}" -j "${jobs_count}" --target \
  llama-cli \
  llama-bench \
  llama-perplexity \
  test-moe-slot-window

echo "=== Built Binaries ==="
ls -lh \
  "${BUILD_DIR}/bin/llama-cli" \
  "${BUILD_DIR}/bin/llama-bench" \
  "${BUILD_DIR}/bin/llama-perplexity" \
  "${BUILD_DIR}/bin/test-moe-slot-window"
