#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: bash run_experimental.sh bench-io [--file GGUF_PATH] [--mb BUDGET_MIB] [--block-kb BLOCK_KIB]
Run upstream tools/moe/bench_read_bw.py + macOS F_NOCACHE true cold-SSD pread microbenchmark.
EOF
}

gguf_file="${AIHT_ROOT}/models/MiniCPM5-15B-A2.5B-Q3_gud-LCO-GGUF/MiniCPM5-15B-A2_5B-Q3_gud-LCO.gguf"
budget_mb=512
block_kb=1320

while [ $# -gt 0 ]; do
  case "$1" in
    -h|--help)
      usage
      exit 0
      ;;
    --file)
      [ $# -ge 2 ] || { echo "ERROR: --file requires a path" >&2; exit 2; }
      gguf_file="$2"
      shift 2
      ;;
    --mb)
      [[ "${2:-}" =~ ^[1-9][0-9]*$ ]] || { echo "ERROR: --mb requires a positive integer" >&2; exit 2; }
      budget_mb="$2"
      shift 2
      ;;
    --block-kb)
      [[ "${2:-}" =~ ^[1-9][0-9]*$ ]] || { echo "ERROR: --block-kb requires a positive integer" >&2; exit 2; }
      block_kb="$2"
      shift 2
      ;;
    *)
      echo "ERROR: unknown argument '$1'" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [ ! -f "${gguf_file}" ]; then
  echo "ERROR: GGUF file not found: ${gguf_file}" >&2
  exit 1
fi

OUT_DIR="${AIHT_ROOT}/artifacts/bench_io"
mkdir -p "${OUT_DIR}"
LOG_FILE="${OUT_DIR}/bench_read_bw_$(date +%Y%m%d_%H%M%S).log"

{
  echo "=== Upstream bench_read_bw.py (default mode) ==="
  python "${AIHT_ROOT}/third_party/llama.cpp-omni/tools/moe/bench_read_bw.py" \
    --file "${gguf_file}" --mb "${budget_mb}" --block-kb "${block_kb}"
  echo ""
  echo "=== macOS F_NOCACHE=1 True Cold NVMe SSD pread Latency & Bandwidth ==="
  python "${AIHT_ROOT}/tools/macos_fnocache_io_bench.py" \
    --file "${gguf_file}" --mb "${budget_mb}" --block-kb "${block_kb}"
} | tee "${LOG_FILE}"

echo "Saved I/O benchmark report to ${LOG_FILE}"
