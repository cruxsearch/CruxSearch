#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
set -a
source .env
set +a

python -m benchmark.cruxsearch.infer \
  --data_dir data \
  --output_dir runs \
  --model "${MODEL_NAME:?Set MODEL_NAME in .env}" \
  --max_iterations "${MAX_ITERATIONS:-50}" \
  --max_concurrent "${LLM_MAX_CONCURRENCY:-20}" \
  "$@"
