#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: bash run_experimental.sh download-model [--model-id MODEL_ID] [--local-dir DIR]
Default MODEL_ID: OpenBMB/MiniCPM5-15B-A2.5B-Q3_gud-LCO-GGUF
EOF
}

model_id="OpenBMB/MiniCPM5-15B-A2.5B-Q3_gud-LCO-GGUF"
local_dir="${AIHT_ROOT}/models/MiniCPM5-15B-A2.5B-Q3_gud-LCO-GGUF"

while [ $# -gt 0 ]; do
  case "$1" in
    -h|--help)
      usage
      exit 0
      ;;
    --model-id)
      [ $# -ge 2 ] || { echo "ERROR: --model-id requires a value" >&2; exit 2; }
      model_id="$2"
      shift 2
      ;;
    --local-dir)
      [ $# -ge 2 ] || { echo "ERROR: --local-dir requires a value" >&2; exit 2; }
      local_dir="$2"
      shift 2
      ;;
    *)
      echo "ERROR: unknown argument '$1'" >&2
      usage >&2
      exit 2
      ;;
  esac
done

mkdir -p "${local_dir}"

python - "${model_id}" "${local_dir}" <<'PY'
import os
import sys
from modelscope.hub.snapshot_download import snapshot_download

model_id, local_dir = sys.argv[1], sys.argv[2]
print(f"[download-model] Downloading {model_id} -> {local_dir} ...", flush=True)
out_dir = snapshot_download(
    model_id=model_id,
    local_dir=local_dir,
    max_workers=4,
)
print(f"[download-model] Completed at: {out_dir}", flush=True)
for entry in sorted(os.listdir(out_dir)):
    full = os.path.join(out_dir, entry)
    if os.path.isfile(full):
        print(f"  {entry}: {os.path.getsize(full) / (1024 * 1024):.2f} MiB", flush=True)
PY
