#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: bash run_experimental.sh baseline [--model GGUF_PATH] [--n-predict N]
Run controlled 6-arm LES 1.0 baseline & lossless equivalence matrix on Apple Silicon Metal:
  Arm 0 (mmap_oracle)       : Full mmap reference (no slot bank) — ground-truth token sequence
  Arm 1 (cold_demand_only)  : F_NOCACHE=1 cold SSD, slot_bank=160, window=0, prefetch=0
  Arm 2 (les_window32_nopf) : F_NOCACHE=1 cold SSD, slot_bank=160, decode_window=32, prefetch=0
  Arm 3 (les_self_router)   : F_NOCACHE=1 cold SSD, slot_bank=160, decode_window=32, self-router lookahead (depth=8)
  Arm 4 (les_trained_d8)    : F_NOCACHE=1 cold SSD, slot_bank=160, decode_window=32, --moe-predictor (depth=8) + prefill_resident=16
  Arm 5 (les_trained_d12)   : F_NOCACHE=1 cold SSD, slot_bank=160, decode_window=40, --moe-predictor (depth=12) + prefill_resident=16
EOF
}

gguf_file="${AIHT_ROOT}/models/MiniCPM5-15B-A2.5B-Q3_gud-LCO-GGUF/MiniCPM5-15B-A2_5B-Q3_gud-LCO.gguf"
n_predict=64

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
    --n-predict)
      [[ "${2:-}" =~ ^[1-9][0-9]*$ ]] || { echo "ERROR: --n-predict requires a positive integer" >&2; exit 2; }
      n_predict="$2"
      shift 2
      ;;
    *)
      echo "ERROR: unknown argument '$1'" >&2
      usage >&2
      exit 2
      ;;
  esac
done

CLI_BIN="${AIHT_ROOT}/build/llama.cpp-omni-metal/bin/llama-cli"
if [ ! -x "${CLI_BIN}" ]; then
  echo "ERROR: ${CLI_BIN} not found; run 'bash run_experimental.sh build' first" >&2
  exit 1
fi
if [ ! -f "${gguf_file}" ]; then
  echo "ERROR: ${gguf_file} not found; run 'bash run_experimental.sh download-model' first" >&2
  exit 1
fi

STAMP="$(date +%Y%m%d_%H%M%S)"
RUN_DIR="${AIHT_ROOT}/artifacts/baseline_${STAMP}"
mkdir -p "${RUN_DIR}"
ln -sfn "baseline_${STAMP}" "${AIHT_ROOT}/artifacts/latest_baseline"

PROMPT="Explain the memory bandwidth bottleneck of Mixture-of-Experts (MoE) inference on mobile devices, and analyze how lookahead expert prefetching overlaps flash I/O with GPU computation in three concise technical paragraphs."

run_arm() {
  local idx="$1"
  local arm="$2"
  local desc="$3"
  local env_kv="$4"
  shift 4
  local log_file="${RUN_DIR}/${idx}_${arm}.log"
  local out_file="${RUN_DIR}/${idx}_${arm}.out.txt"
  local meta_file="${RUN_DIR}/${idx}_${arm}.meta.json"

  echo ">>> Running [${idx}_${arm}]: ${desc}"
  # shellcheck disable=SC2086
  env ${env_kv} /usr/bin/time -l "${CLI_BIN}" \
    -m "${gguf_file}" \
    -p "${PROMPT}" \
    -n "${n_predict}" \
    --temp 0 \
    -s 42 \
    -ngl 99 \
    -c 512 \
    --no-warmup \
    --simple-io \
    --no-display-prompt \
    --single-turn \
    "$@" >"${out_file}" 2>"${log_file}"

  python - "${meta_file}" "${arm}" "${desc}" "${log_file}" "${out_file}" <<'PY'
import json, sys
path_meta, arm, desc, log_f, out_f = sys.argv[1:6]
with open(path_meta, "w", encoding="utf-8") as f:
    json.dump({"arm": arm, "description": desc, "log_file": log_f, "out_file": out_f}, f, indent=2, ensure_ascii=False)
PY
}

SWEEP_FILE="${RUN_DIR}/trained_pred_sweep.txt"

run_arm "00" "mmap_oracle" \
  "Full mmap reference (no slot bank, OS page cache)" \
  "LLAMA_MOE_F_NOCACHE=0"

run_arm "01" "cold_demand_only" \
  "Cold SSD (F_NOCACHE=1), slot_bank=160, window=0, prefetch=0" \
  "LLAMA_MOE_F_NOCACHE=1 LLAMA_MOE_LOOKAHEAD_PREFETCH=0" \
  --moe-slot-bank 160 --moe-decode-window 0

run_arm "02" "les_window32_nopf" \
  "Cold SSD (F_NOCACHE=1), slot_bank=160, decode_window=32, prefetch=0" \
  "LLAMA_MOE_F_NOCACHE=1 LLAMA_MOE_LOOKAHEAD_PREFETCH=0" \
  --moe-slot-bank 160 --moe-decode-window 32

run_arm "03" "les_self_router_d8" \
  "Cold SSD (F_NOCACHE=1), window=32, self-router lookahead (depth=8)" \
  "LLAMA_MOE_F_NOCACHE=1 LLAMA_MOE_LOOKAHEAD_PREFETCH=1 LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH=8" \
  --moe-slot-bank 160 --moe-decode-window 32

run_arm "04" "les_trained_pred_d8" \
  "Cold SSD (F_NOCACHE=1), window=32, --moe-predictor (depth=8) + prefill_resident=16" \
  "LLAMA_MOE_F_NOCACHE=1 LLAMA_MOE_LOOKAHEAD_PREFETCH=1 LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH=8 LLAMA_MOE_SWEEP=${SWEEP_FILE}" \
  --moe-slot-bank 160 --moe-decode-window 32 --moe-prefill-resident 16 --moe-predictor

run_arm "05" "les_trained_pred_d12" \
  "Cold SSD (F_NOCACHE=1), window=40, --moe-predictor (depth=12) + prefill_resident=16" \
  "LLAMA_MOE_F_NOCACHE=1 LLAMA_MOE_LOOKAHEAD_PREFETCH=1 LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH=12" \
  --moe-slot-bank 160 --moe-decode-window 40 --moe-prefill-resident 16 --moe-predictor

python "${AIHT_ROOT}/tools/analyze_les_sweep.py" \
  --runs-dir "${RUN_DIR}" \
  --sweep-file "${SWEEP_FILE}" \
  --prewarm-out "${RUN_DIR}/prewarm_top24.txt" \
  --prewarm-k 24 \
  --json-out "${RUN_DIR}/summary.json" \
  --md-out "${RUN_DIR}/summary.md"

echo ""
echo "=== Offline Constrained Slot-Bank Policy Simulation on Recorded Sweep ==="
python "${AIHT_ROOT}/studio/app.py" --simulate "${SWEEP_FILE}" | tee "${RUN_DIR}/policy_simulation.txt"
echo "Baseline completed. Summary: ${RUN_DIR}/summary.md"
