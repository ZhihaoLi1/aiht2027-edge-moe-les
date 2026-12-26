#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: bash run_experimental.sh ablate-policy [--model GGUF_PATH] [--n-predict N]
Run controlled ablation comparing upstream LES LRU/fixed-depth vs LFU-Decay eviction,
hot-expert pinning, adaptive prefetch gating, and entropy-planned per-layer windows.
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
[ -x "${CLI_BIN}" ] || { echo "ERROR: ${CLI_BIN} missing" >&2; exit 1; }
[ -f "${gguf_file}" ] || { echo "ERROR: ${gguf_file} missing" >&2; exit 1; }

STAMP="$(date +%Y%m%d_%H%M%S)"
RUN_DIR="${AIHT_ROOT}/artifacts/ablate_${STAMP}"
mkdir -p "${RUN_DIR}"
ln -sfn "ablate_${STAMP}" "${AIHT_ROOT}/artifacts/latest_ablate"

PROMPT="Explain the memory bandwidth bottleneck of Mixture-of-Experts (MoE) inference on mobile devices, and analyze how lookahead expert prefetching overlaps flash I/O with GPU computation in three concise technical paragraphs."

LAYER_WIN_ENV=""
if [ -f "${AIHT_ROOT}/artifacts/latest_baseline/layer_windows_plan_avg32.env" ]; then
  LAYER_WIN_ENV="$(cat "${AIHT_ROOT}/artifacts/latest_baseline/layer_windows_plan_avg32.env")"
fi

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

run_arm "00" "mmap_oracle" \
  "Full mmap oracle reference" \
  "LLAMA_MOE_F_NOCACHE=0"

run_arm "01" "d8_lru_base" \
  "w=32, d=8, LRU (upstream LES 1.0)" \
  "LLAMA_MOE_F_NOCACHE=1 LLAMA_MOE_LOOKAHEAD_PREFETCH=1 LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH=8 LLAMA_MOE_EVICT_POLICY=lru" \
  --moe-slot-bank 160 --moe-decode-window 32 --moe-prefill-resident 16 --moe-predictor

run_arm "02" "d8_lfu_decay" \
  "w=32, d=8, LFU-Decay (interval=32)" \
  "LLAMA_MOE_F_NOCACHE=1 LLAMA_MOE_LOOKAHEAD_PREFETCH=1 LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH=8 LLAMA_MOE_EVICT_POLICY=lfu-decay LLAMA_MOE_LFU_DECAY_INTERVAL=32" \
  --moe-slot-bank 160 --moe-decode-window 32 --moe-prefill-resident 16 --moe-predictor

run_arm "03" "d8_lfu_gated" \
  "w=32, d=8, LFU-Decay + hot_pin=3 + pf_adaptive=1" \
  "LLAMA_MOE_F_NOCACHE=1 LLAMA_MOE_LOOKAHEAD_PREFETCH=1 LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH=8 LLAMA_MOE_EVICT_POLICY=lfu-decay LLAMA_MOE_LFU_DECAY_INTERVAL=32 LLAMA_MOE_HOT_PIN_MIN=3 LLAMA_MOE_PREFETCH_ADAPTIVE=1" \
  --moe-slot-bank 160 --moe-decode-window 32 --moe-prefill-resident 16 --moe-predictor

run_arm "04" "d12_lru_base" \
  "w=40, d=12, LRU unthrottled (regression baseline)" \
  "LLAMA_MOE_F_NOCACHE=1 LLAMA_MOE_LOOKAHEAD_PREFETCH=1 LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH=12 LLAMA_MOE_EVICT_POLICY=lru" \
  --moe-slot-bank 160 --moe-decode-window 40 --moe-prefill-resident 16 --moe-predictor

run_arm "05" "d12_lfu_gated" \
  "w=40, d=12, LFU-Decay + hot_pin=3 + max_read=6 + adaptive=1" \
  "LLAMA_MOE_F_NOCACHE=1 LLAMA_MOE_LOOKAHEAD_PREFETCH=1 LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH=12 LLAMA_MOE_EVICT_POLICY=lfu-decay LLAMA_MOE_LFU_DECAY_INTERVAL=32 LLAMA_MOE_HOT_PIN_MIN=3 LLAMA_MOE_PREFETCH_MAX_READ=6 LLAMA_MOE_PREFETCH_ADAPTIVE=1" \
  --moe-slot-bank 160 --moe-decode-window 40 --moe-prefill-resident 16 --moe-predictor

if [ -n "${LAYER_WIN_ENV}" ]; then
  run_arm "06" "d8_lfu_layerwin" \
    "avg32 entropy-planned windows + LFU-Decay + adaptive=1" \
    "LLAMA_MOE_F_NOCACHE=1 LLAMA_MOE_LOOKAHEAD_PREFETCH=1 LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH=8 LLAMA_MOE_EVICT_POLICY=lfu-decay LLAMA_MOE_LFU_DECAY_INTERVAL=32 LLAMA_MOE_HOT_PIN_MIN=3 LLAMA_MOE_PREFETCH_ADAPTIVE=1 LLAMA_MOE_LAYER_WINDOWS=${LAYER_WIN_ENV}" \
    --moe-slot-bank 160 --moe-decode-window 32 --moe-prefill-resident 16 --moe-predictor
fi

python "${AIHT_ROOT}/tools/analyze_les_sweep.py" \
  --runs-dir "${RUN_DIR}" \
  --json-out "${RUN_DIR}/summary.json" \
  --md-out "${RUN_DIR}/summary.md"

echo "=== Policy Counters ==="
grep -H "policy-stats:" "${RUN_DIR}"/*.log || true
echo "Ablation completed. Summary: ${RUN_DIR}/summary.md"
