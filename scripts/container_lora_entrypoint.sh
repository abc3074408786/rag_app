#!/usr/bin/env bash
set -euo pipefail

REQS_FILE="${LORA_PIP_REQUIREMENTS:-/workspace/requirements-train.txt}"
VENV_DIR="${LORA_VENV_DIR:-/workspace/.venv-train}"
DEPS_DIR="${LORA_DEPS_DIR:-/workspace/.pydeps-train}"
NO_DEPS_PACKAGES="${LORA_PIP_NO_DEPS_PACKAGES:-}"
SKIP_INSTALL="$(printf '%s' "${LORA_SKIP_PIP_INSTALL:-false}" | tr '[:upper:]' '[:lower:]')"
PYTHON_BIN=""
RUNTIME_PYTHON=""
INSTALL_MODE=""

if [[ -z "$NO_DEPS_PACKAGES" && "$REQS_FILE" == "/workspace/requirements-quantize-vllm-latest.txt" ]]; then
  # Keep the image-provided vLLM/transformers/compressed-tensors stack intact
  # except for the quantization toolchain itself. Qwen3.5/3.6 quantization on
  # transformers 5.x needs newer source builds of both compressed-tensors and
  # llm-compressor than the image-bundled / PyPI combinations we tested.
  if [[ -d "/workspace/vendor/compressed-tensors" && -d "/workspace/vendor/llm-compressor" ]]; then
    NO_DEPS_PACKAGES="/workspace/vendor/compressed-tensors /workspace/vendor/llm-compressor"
  else
    NO_DEPS_PACKAGES="git+https://github.com/neuralmagic/compressed-tensors.git git+https://github.com/vllm-project/llm-compressor.git"
  fi
fi

# The vendored quantization packages may be copied into /workspace without their
# .git directories. Their setup.py files use setuptools_scm, so provide explicit
# local versions to make source builds reproducible in that layout.
: "${SETUPTOOLS_SCM_PRETEND_VERSION_FOR_COMPRESSED_TENSORS:=0.15.1a2}"
: "${SETUPTOOLS_SCM_PRETEND_VERSION_FOR_LLMCOMPRESSOR:=0.0.0+local}"
export SETUPTOOLS_SCM_PRETEND_VERSION_FOR_COMPRESSED_TENSORS
export SETUPTOOLS_SCM_PRETEND_VERSION_FOR_LLMCOMPRESSOR

for candidate in python python3; do
  if command -v "$candidate" >/dev/null 2>&1; then
    PYTHON_BIN="$(command -v "$candidate")"
    break
  fi
done

if [[ -z "$PYTHON_BIN" ]]; then
  echo "ERROR: neither python nor python3 is available in the training container." >&2
  exit 1
fi

prepare_venv() {
  local requirements_hash
  local stamp_file
  local venv_python="$VENV_DIR/bin/python"
  local venv_activate="$VENV_DIR/bin/activate"

  if [[ ! -f "$REQS_FILE" ]]; then
    echo "ERROR: training requirements file not found: $REQS_FILE" >&2
    exit 1
  fi

  if [[ ! -x "$venv_python" || ! -f "$venv_activate" ]]; then
    rm -rf "$VENV_DIR"
    "$PYTHON_BIN" -m venv "$VENV_DIR" --system-site-packages >/dev/null 2>&1 || return 1
  fi

  if [[ ! -x "$venv_python" || ! -f "$venv_activate" ]]; then
    return 1
  fi

  # shellcheck disable=SC1090
  source "$venv_activate" || return 1

  requirements_hash="$(sha256sum "$REQS_FILE" | awk '{print $1}')"
  stamp_file="$VENV_DIR/.requirements-train.sha256"

  if [[ ! -f "$stamp_file" ]] || [[ "$(cat "$stamp_file")" != "$requirements_hash" ]]; then
    "$venv_python" -m pip install --upgrade pip setuptools wheel || return 1
    "$venv_python" -m pip install -r "$REQS_FILE" || return 1
    printf '%s\n' "$requirements_hash" > "$stamp_file"
  fi
}

prepare_target_deps() {
  local requirements_hash
  local stamp_file
  local stamp_value
  local extra_hash

  if [[ ! -f "$REQS_FILE" ]]; then
    echo "ERROR: training requirements file not found: $REQS_FILE" >&2
    exit 1
  fi

  mkdir -p "$DEPS_DIR"
  requirements_hash="$(sha256sum "$REQS_FILE" | awk '{print $1}')"
  stamp_file="$DEPS_DIR/.requirements-train.sha256"
  extra_hash="$(printf '%s' "$NO_DEPS_PACKAGES" | sha256sum | awk '{print $1}')"
  stamp_value="${requirements_hash}|${extra_hash}|target-clean-v4-scm-pretend-version"

  if [[ ! -f "$stamp_file" ]] || [[ "$(cat "$stamp_file")" != "$stamp_value" ]]; then
    find "$DEPS_DIR" -mindepth 1 -maxdepth 1 ! -name '.requirements-train.sha256' -exec rm -rf {} +
    "$PYTHON_BIN" -m pip install -r "$REQS_FILE" --target "$DEPS_DIR" --upgrade
    if [[ -n "$NO_DEPS_PACKAGES" ]]; then
      # Install selected packages without pulling their declared dependency tree.
      # This is useful when we want to keep the image-provided GPU runtime stack
      # (for example vLLM/transformers/compressed-tensors) authoritative.
      # shellcheck disable=SC2206
      local no_deps_args=( $NO_DEPS_PACKAGES )
      "$PYTHON_BIN" -m pip install --no-deps --target "$DEPS_DIR" --upgrade "${no_deps_args[@]}"
    fi
    # Keep the container's built-in GPU runtime packages authoritative. Some
    # quantization dependencies may pull a CPU-only torch wheel into --target,
    # which would shadow the image's CUDA-enabled torch on PYTHONPATH.
    rm -rf \
      "$DEPS_DIR"/torch \
      "$DEPS_DIR"/torch-* \
      "$DEPS_DIR"/torchvision \
      "$DEPS_DIR"/torchvision-* \
      "$DEPS_DIR"/torchaudio \
      "$DEPS_DIR"/torchaudio-* \
      "$DEPS_DIR"/vllm \
      "$DEPS_DIR"/vllm-*
    printf '%s\n' "$stamp_value" > "$stamp_file"
  fi

  export PYTHONPATH="$DEPS_DIR${PYTHONPATH:+:$PYTHONPATH}"
}

case "$SKIP_INSTALL" in
  1|true|yes)
    if [[ -x "$VENV_DIR/bin/python" ]]; then
      # shellcheck disable=SC1090
      source "$VENV_DIR/bin/activate"
      INSTALL_MODE="venv"
    elif [[ -d "$DEPS_DIR" ]]; then
      export PYTHONPATH="$DEPS_DIR${PYTHONPATH:+:$PYTHONPATH}"
      INSTALL_MODE="target"
    fi
    ;;
  *)
    if prepare_venv; then
      INSTALL_MODE="venv"
    else
      prepare_target_deps
      INSTALL_MODE="target"
    fi
    ;;
esac

if command -v python >/dev/null 2>&1; then
  RUNTIME_PYTHON="$(command -v python)"
else
  RUNTIME_PYTHON="$PYTHON_BIN"
fi

if [[ "${1:-}" == "python" ]]; then
  shift
  set -- "$RUNTIME_PYTHON" "$@"
fi

"$RUNTIME_PYTHON" - <<'PY'
try:
    import torch
    print(f"Training container torch={torch.__version__}, cuda={torch.cuda.is_available()}")
except Exception as exc:
    print(f"WARN: torch import failed: {exc}")
PY

echo "Training dependency mode: ${INSTALL_MODE:-system}"

exec "$@"
