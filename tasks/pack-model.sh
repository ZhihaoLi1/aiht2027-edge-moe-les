#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: bash run_experimental.sh pack-model --model SRC_GGUF --out DST_LES_GGUF [--thinking keep|off|on]
Repack a standard GGUF into the LES 1.0 expert-major 4096-aligned single-file format,
then run byte-for-byte verify and header probe.
EOF
}

src=""
dst=""
thinking="keep"

while [ $# -gt 0 ]; do
  case "$1" in
    -h|--help)
      usage
      exit 0
      ;;
    --model)
      [ $# -ge 2 ] || { echo "ERROR: --model requires a path" >&2; exit 2; }
      src="$2"
      shift 2
      ;;
    --out)
      [ $# -ge 2 ] || { echo "ERROR: --out requires a path" >&2; exit 2; }
      dst="$2"
      shift 2
      ;;
    --thinking)
      [ $# -ge 2 ] || { echo "ERROR: --thinking requires keep|off|on" >&2; exit 2; }
      thinking="$2"
      shift 2
      ;;
    *)
      echo "ERROR: unknown argument '$1'" >&2
      usage >&2
      exit 2
      ;;
  esac
done

[ -f "${src}" ] || { echo "ERROR: source GGUF not found: ${src}" >&2; exit 1; }
[ -n "${dst}" ] || { echo "ERROR: --out is required" >&2; exit 2; }

CONV="${AIHT_ROOT}/third_party/llama.cpp-omni/tools/moe/convert_les_gguf.py"
mkdir -p "$(dirname "${dst}")"

echo "[1/3] Packing ${src} -> ${dst} (thinking=${thinking})..."
python "${CONV}" pack --model "${src}" --out "${dst}" --thinking "${thinking}"

echo "[2/3] Verifying byte-exact integrity vs source..."
python "${CONV}" verify --model "${src}" --packed "${dst}"

echo "[3/3] Probing LES layout header..."
python "${CONV}" probe --packed "${dst}" | head -n 40
