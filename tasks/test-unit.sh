#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: bash run_experimental.sh test-unit [--model GGUF_PATH]
Run upstream test-moe-slot-window assertions across 3 configurations:
  1) Basic decode window residency & prefill isolation (LLAMA_MOE_DECODE_WINDOW=16)
  2) Lookahead prefetch & unified slot bank (LLAMA_MOE_LOOKAHEAD_PREFETCH=1)
  3) Slow I/O demand preemption under in-flight prefetch (LLAMA_MOE_READ_DELAY_US=10000)
EOF
}

gguf_file="${AIHT_ROOT}/models/MiniCPM5-15B-A2.5B-Q3_gud-LCO-GGUF/MiniCPM5-15B-A2_5B-Q3_gud-LCO.gguf"

while [ $# -gt 0 ]; do
  case "$1" in
    -h|--help)
      usage
      exit 0
      ;;
    --model)
      [ $# -ge 2 ] || { echo "ERROR: --model requires a path" >&2; exit 2; }
      gguf_file="$2"
      shift 2
      ;;
    *)
      echo "ERROR: unknown argument '$1'" >&2
      usage >&2
      exit 2
      ;;
  esac
done

TEST_BIN="${AIHT_ROOT}/build/llama.cpp-omni-metal/bin/test-moe-slot-window"
if [ ! -x "${TEST_BIN}" ]; then
  echo "ERROR: test binary not found at ${TEST_BIN}; run 'bash run_experimental.sh build' first" >&2
  exit 1
fi
if [ ! -f "${gguf_file}" ]; then
  echo "ERROR: model file not found at ${gguf_file}" >&2
  exit 1
fi

OUT_DIR="${AIHT_ROOT}/artifacts/unit_tests"
mkdir -p "${OUT_DIR}"
LOG_FILE="${OUT_DIR}/test_moe_slot_window_$(date +%Y%m%d_%H%M%S).log"

{
  echo "[1/3] Running basic decode window & prefill isolation test..."
  LLAMA_MOE_DECODE_WINDOW=16 LLAMA_MOE_LOOKAHEAD_PREFETCH=0 "${TEST_BIN}" "${gguf_file}"

  echo "[2/3] Running lookahead prefetch + unified bank oracle test..."
  LLAMA_MOE_DECODE_WINDOW=16 LLAMA_MOE_LOOKAHEAD_PREFETCH=1 LLAMA_MOE_PREFETCH_UNIFIED=1 "${TEST_BIN}" "${gguf_file}"

  echo "[3/3] Running slow-read concurrency preemption test (10ms artificial read delay)..."
  LLAMA_MOE_DECODE_WINDOW=16 LLAMA_MOE_LOOKAHEAD_PREFETCH=1 LLAMA_MOE_PREFETCH_UNIFIED=1 LLAMA_MOE_READ_DELAY_US=10000 "${TEST_BIN}" "${gguf_file}"

  echo "ALL 3 LES SLOT-WINDOW INVARIANT SUITES PASSED."
} 2>&1 | tee "${LOG_FILE}"
