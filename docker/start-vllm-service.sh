#!/usr/bin/env bash
set -euo pipefail
SERVICE="${1:?用法: start-vllm-service.sh <llm|embed|rerank>}"
PORT="${VLLM_PORT:-8000}"
TRUST_REMOTE="${VLLM_TRUST_REMOTE_CODE:-false}"
DOWNLOAD_DIR="${VLLM_DOWNLOAD_DIR:-/root/.cache/huggingface}"
if command -v python &>/dev/null; then PYTHON=python; elif command -v python3 &>/dev/null; then PYTHON=python3; else echo "no python" >&2; exit 1; fi
case "$SERVICE" in
  llm) MODEL_PATH="${VLLM_LLM_MODEL_PATH:?}"; SERVED_NAME="${VLLM_LLM_SERVED_MODEL_NAME:-$MODEL_PATH}"; DTYPE="${VLLM_LLM_DTYPE:-auto}"; MAX_MODEL_LEN="${VLLM_LLM_MAX_MODEL_LEN:-32768}"; GPU_MEM="${VLLM_LLM_GPU_MEMORY_UTILIZATION:-0.90}"; EXTRA="${VLLM_LLM_EXTRA_ARGS:-}" ;;
  embed) MODEL_PATH="${VLLM_EMBED_MODEL_PATH:?}"; SERVED_NAME="${VLLM_EMBED_SERVED_MODEL_NAME:-$MODEL_PATH}"; DTYPE="${VLLM_EMBED_DTYPE:-auto}"; MAX_MODEL_LEN="${VLLM_EMBED_MAX_MODEL_LEN:-512}"; GPU_MEM="${VLLM_EMBED_GPU_MEMORY_UTILIZATION:-0.10}"; EXTRA="${VLLM_EMBED_EXTRA_ARGS:-}" ;;
  rerank) MODEL_PATH="${VLLM_RERANK_MODEL_PATH:?}"; SERVED_NAME="${VLLM_RERANK_SERVED_MODEL_NAME:-$MODEL_PATH}"; DTYPE="${VLLM_RERANK_DTYPE:-auto}"; MAX_MODEL_LEN="${VLLM_RERANK_MAX_MODEL_LEN:-1024}"; GPU_MEM="${VLLM_RERANK_GPU_MEMORY_UTILIZATION:-0.10}"; EXTRA="${VLLM_RERANK_EXTRA_ARGS:-}" ;;
  *) echo "unknown: $SERVICE" >&2; exit 1 ;;
esac
EXTRA="${EXTRA//\'/}"
CMD=("$PYTHON" -m vllm.entrypoints.openai.api_server --model "$MODEL_PATH" --served-model-name "$SERVED_NAME" --dtype "$DTYPE" --max-model-len "$MAX_MODEL_LEN" --gpu-memory-utilization "$GPU_MEM" --port "$PORT" --download-dir "$DOWNLOAD_DIR")
[ "$TRUST_REMOTE" = "true" ] && CMD+=(--trust-remote-code)
if [ -n "$EXTRA" ]; then CMD+=($EXTRA); fi
echo "=== vLLM $SERVICE === cmd: ${CMD[*]}"
exec "${CMD[@]}"
