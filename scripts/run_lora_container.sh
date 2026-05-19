#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [[ $# -eq 0 ]]; then
  cat <<'EOF'
Usage:
  bash scripts/run_lora_container.sh <command...>

Examples:
  export LORA_TRAIN_IMAGE='your-arm64-pytorch-image'
  bash scripts/run_lora_container.sh bash
  bash scripts/run_lora_container.sh python scripts/train_lora.py --help
  bash scripts/run_lora_container.sh python scripts/merge_lora.py --help
  export LORA_PIP_REQUIREMENTS='/workspace/requirements-quantize.txt'
  bash scripts/run_lora_container.sh python scripts/quantize_nvfp4.py --help
EOF
  exit 1
fi

if [[ -z "${LORA_TRAIN_IMAGE:-}" ]]; then
  echo "ERROR: set LORA_TRAIN_IMAGE to a DGX Spark-compatible training image." >&2
  exit 1
fi

cd "$ROOT_DIR"

exec docker compose \
  --profile manual \
  -f docker-compose.dgx-spark.yml \
  -f docker-compose.dgx-spark.train.yml \
  run --rm --no-deps lora-train "$@"
