#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: bash run_experimental.sh ablate-35b [--model LES_GGUF] [--n-predict N]
Run cross-geometry validation on MiniCPM-V-4.7-35B-A3B (qwen35moe, 40L x 256E / top-8).
EOF
}

gguf_file="${AIHT_ROOT}/models/MiniCPM-V-4.7-35B-A3B-gguf/MiniCPM-V-4_7-35B-A3B-mix_q3gud_im-LES.gguf"
plain_oracle="${AIHT_ROOT}/models/MiniCPM-V-4.7-35B-A3B-gguf/MiniCPM-V-4_7-35B-A3B-mix_q3gud_im.gguf"
n_predict=48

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
[ -x "${CLI_BIN}" ] || { echo "ERROR: ${CLI_BIN} missing" >&2; exit 1; }
[ -f "${gguf_file}" ] || { echo "ERROR: ${gguf_file} missing" >&2; exit 1; }

STAMP="$(date +%Y%m%d_%H%M%S)"
RUN_DIR="${AIHT_ROOT}/artifacts/ablate35b_${STAMP}"
mkdir -p "${RUN_DIR}"
ln -sfn "ablate35b_${STAMP}" "${AIHT_ROOT}/artifacts/latest_ablate35b"

PROMPT="Explain the memory bandwidth bottleneck of Mixture-of-Experts (MoE) inference on mobile devices, and analyze how lookahead expert prefetching overlaps flash I/O with GPU computation in three concise technical paragraphs."

run_arm() {
  local idx="$1"
  local arm="$2"
  local desc="$3"
  local env_kv="$4"
  local model_path="$5"
  shift 5
  local log_file="${RUN_DIR}/${idx}_${arm}.log"
  local out_file="${RUN_DIR}/${idx}_${arm}.out.txt"
  local meta_file="${RUN_DIR}/${idx}_${arm}.meta.json"

  echo ">>> Running [${idx}_${arm}]: ${desc}"
  # shellcheck disable=SC2086
  env ${env_kv} /usr/bin/time -l "${CLI_BIN}" \
    -m "${model_path}" \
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

SWEEP_FILE="${RUN_DIR}/v47_35b_sweep.txt"

run_arm "00" "mmap_oracle" \
  "35B plain GGUF full mmap oracle reference" \
  "LLAMA_MOE_F_NOCACHE=0" \
  "${plain_oracle}"

run_arm "01" "cold_demand_only" \
  "35B cold SSD, bank=256, window=0, pf=0" \
  "LLAMA_MOE_F_NOCACHE=1 LLAMA_MOE_LOOKAHEAD_PREFETCH=0" \
  "${gguf_file}" \
  --moe-slot-bank 256 --moe-decode-window 0

run_arm "02" "w24_d8_lru_base" \
  "35B w=24, d=8, LRU (upstream LES 1.0)" \
  "LLAMA_MOE_F_NOCACHE=1 LLAMA_MOE_LOOKAHEAD_PREFETCH=1 LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH=8 LLAMA_MOE_EVICT_POLICY=lru LLAMA_MOE_SWEEP=${SWEEP_FILE}" \
  "${gguf_file}" \
  --moe-slot-bank 256 --moe-decode-window 24 --moe-prefill-resident 16

run_arm "03" "w24_d8_lfu_decay" \
  "35B w=24, d=8, LFU-Decay (interval=32)" \
  "LLAMA_MOE_F_NOCACHE=1 LLAMA_MOE_LOOKAHEAD_PREFETCH=1 LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH=8 LLAMA_MOE_EVICT_POLICY=lfu-decay LLAMA_MOE_LFU_DECAY_INTERVAL=32" \
  "${gguf_file}" \
  --moe-slot-bank 256 --moe-decode-window 24 --moe-prefill-resident 16

run_arm "04" "w24_d8_lfu_gated" \
  "35B w=24, d=8, LFU-Decay + hot_pin=3 + pf_adaptive=1" \
  "LLAMA_MOE_F_NOCACHE=1 LLAMA_MOE_LOOKAHEAD_PREFETCH=1 LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH=8 LLAMA_MOE_EVICT_POLICY=lfu-decay LLAMA_MOE_LFU_DECAY_INTERVAL=32 LLAMA_MOE_HOT_PIN_MIN=3 LLAMA_MOE_PREFETCH_ADAPTIVE=1" \
  "${gguf_file}" \
  --moe-slot-bank 256 --moe-decode-window 24 --moe-prefill-resident 16

run_arm "05" "w32_d8_lru_base" \
  "35B w=32, d=8, LRU (upstream LES 1.0)" \
  "LLAMA_MOE_F_NOCACHE=1 LLAMA_MOE_LOOKAHEAD_PREFETCH=1 LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH=8 LLAMA_MOE_EVICT_POLICY=lru" \
  "${gguf_file}" \
  --moe-slot-bank 256 --moe-decode-window 32 --moe-prefill-resident 16

run_arm "06" "w32_d8_lfu_gated" \
  "35B w=32, d=8, LFU-Decay + hot_pin=3 + pf_adaptive=1" \
  "LLAMA_MOE_F_NOCACHE=1 LLAMA_MOE_LOOKAHEAD_PREFETCH=1 LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH=8 LLAMA_MOE_EVICT_POLICY=lfu-decay LLAMA_MOE_LFU_DECAY_INTERVAL=32 LLAMA_MOE_HOT_PIN_MIN=3 LLAMA_MOE_PREFETCH_ADAPTIVE=1" \
  "${gguf_file}" \
  --moe-slot-bank 256 --moe-decode-window 32 --moe-prefill-resident 16

python "${AIHT_ROOT}/tools/analyze_les_sweep.py" \
  --runs-dir "${RUN_DIR}" \
  --sweep-file "${SWEEP_FILE}" \
  --prewarm-out "${RUN_DIR}/prewarm_top24.txt" \
  --prewarm-k 24 \
  --json-out "${RUN_DIR}/summary.json" \
  --md-out "${RUN_DIR}/summary.md"

echo "35B cross-geometry validation completed. Summary: ${RUN_DIR}/summary.md"
