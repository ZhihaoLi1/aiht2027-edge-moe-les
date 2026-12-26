#!/usr/bin/env bash
set -euo pipefail

if [ "${1:-}" = "-h" ] || [ "${1:-}" = "--help" ]; then
  echo "Usage: bash run_experimental.sh env-check"
  exit 0
fi
if [ $# -ne 0 ]; then
  echo "ERROR: env-check accepts no positional arguments" >&2
  exit 2
fi

REPO="${AIHT_ROOT}/third_party/llama.cpp-omni"

echo "=== Hardware & OS ==="
echo "Chip       : $(sysctl -n machdep.cpu.brand_string)"
echo "Memory     : $(expr "$(sysctl -n hw.memsize)" / 1073741824) GiB"
echo "macOS      : $(sw_vers -productVersion)"
echo "Disk Free  : $(df -h "${AIHT_ROOT}" | awk 'NR==2 {print $4 " available on " $1}')"

echo "=== Toolchain ==="
echo "Python     : $(python --version)"
echo "CMake      : $(cmake --version | head -n 1)"
echo "Ninja      : $(ninja --version)"
echo "Clang++    : $(clang++ --version | head -n 1)"

echo "=== Upstream Baseline ==="
if [ -d "${REPO}/.git" ]; then
  echo "Repo       : ${REPO}"
  echo "Base SHA   : $(git -C "${REPO}" rev-parse HEAD)"
  echo "Commit     : $(git -C "${REPO}" log -1 --format='%ci %s')"
else
  echo "ERROR: missing ${REPO}" >&2
  exit 1
fi
