#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
set -a
source .env
set +a

run_dir="${1:?Usage: run_eval.sh RUN_DIRECTORY [OPTIONS]}"
shift
python -m benchmark.cruxsearch.eval \
  --run_dir "$run_dir" \
  --data_dir data \
  --judge_model "${JUDGE_MODEL:?Set JUDGE_MODEL in .env}" \
  "$@"
