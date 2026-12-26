#!/usr/bin/env bash
set -euo pipefail

AIHT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
AIHT_TASKS_DIR="${AIHT_ROOT}/tasks"
AIHT_VENV_DIR="${AIHT_VENV_DIR:-${AIHT_ROOT}/.venv}"

usage() {
  cat <<'EOF'
Usage:
  bash run_experimental.sh <task> [task_args...]
  bash run_experimental.sh --list
  bash run_experimental.sh --help

Unified entrypoint for AIHT2027 Topic 7.3 (Edge MoE LES Co-Optimization).
Tasks are resolved from tasks/<task>.sh without modifying this entrypoint.

Standard tasks:
  env-check       Verify toolchain, Metal runtime, disk space, and upstream base commit
  build           Configure & build third_party/llama.cpp-omni (Apple Silicon Metal)
  test-unit       Run upstream LES unit tests (e.g., test-moe-slot-window)
  bench-io        Measure local SSD preadv / sequential & random bandwidth
  download-model  Download official LES reference model(s) from ModelScope into models/
  baseline        Run lossless token-exact check + demand-only vs LES 1.0 benchmark
  analyze-trace   Parse benchmark logs / traces into structured Markdown & JSON reports
EOF
}

list_tasks() {
  if [ ! -d "${AIHT_TASKS_DIR}" ]; then
    echo "No tasks directory found at ${AIHT_TASKS_DIR}" >&2
    return 1
  fi
  for script_file in "${AIHT_TASKS_DIR}"/*.sh; do
    [ -f "${script_file}" ] || continue
    basename "${script_file}" .sh
  done | sort
}

if [ $# -eq 0 ]; then
  usage >&2
  exit 2
fi

case "$1" in
  -h|--help)
    if [ $# -ne 1 ]; then
      echo "ERROR: --help takes no extra arguments" >&2
      exit 2
    fi
    usage
    exit 0
    ;;
  --list)
    if [ $# -ne 1 ]; then
      echo "ERROR: --list takes no extra arguments" >&2
      exit 2
    fi
    list_tasks
    exit 0
    ;;
  -*)
    echo "ERROR: unknown option '$1' (see --help)" >&2
    exit 2
    ;;
esac

task_name="$1"
shift

if [[ ! "${task_name}" =~ ^[a-z0-9][a-z0-9_-]*$ ]]; then
  echo "ERROR: invalid task name '${task_name}' (must match ^[a-z0-9][a-z0-9_-]*$)" >&2
  exit 2
fi

task_script="${AIHT_TASKS_DIR}/${task_name}.sh"
if [ ! -f "${task_script}" ]; then
  echo "ERROR: task '${task_name}' not found at ${task_script}" >&2
  echo "Available tasks:" >&2
  list_tasks >&2 || true
  exit 2
fi

export AIHT_ROOT
export AIHT_TASKS_DIR
export AIHT_VENV_DIR
if [ -d "${AIHT_VENV_DIR}/bin" ]; then
  export PATH="${AIHT_VENV_DIR}/bin:${PATH}"
fi

exec bash "${task_script}" "$@"
