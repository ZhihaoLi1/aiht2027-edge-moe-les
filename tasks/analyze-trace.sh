#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: bash run_experimental.sh analyze-trace [--runs-dir DIR]
Re-analyze an existing baseline artifacts directory (defaults to artifacts/latest_baseline).
EOF
}

runs_dir="${AIHT_ROOT}/artifacts/latest_baseline"

while [ $# -gt 0 ]; do
  case "$1" in
    -h|--help)
      usage
      exit 0
      ;;
    --runs-dir)
      [ $# -ge 2 ] || { echo "ERROR: --runs-dir requires a directory" >&2; exit 2; }
      runs_dir="$2"
      shift 2
      ;;
    *)
      echo "ERROR: unknown argument '$1'" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [ ! -d "${runs_dir}" ]; then
  echo "ERROR: directory not found: ${runs_dir}" >&2
  exit 1
fi

python "${AIHT_ROOT}/tools/analyze_les_sweep.py" \
  --runs-dir "${runs_dir}" \
  --sweep-file "${runs_dir}/trained_pred_sweep.txt" \
  --prewarm-out "${runs_dir}/prewarm_top24.txt" \
  --prewarm-k 24 \
  --json-out "${runs_dir}/summary.json" \
  --md-out "${runs_dir}/summary.md"
