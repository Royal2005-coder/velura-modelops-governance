#!/usr/bin/env bash
set -euo pipefail

# VELURA Workstation RTX 4060 (8 GiB VRAM) llama.cpp Server Launch Script
# Budget: <= 5.5 GiB (5632 MiB) VRAM using Q4_K_M 7B/8B GGUF, n_ctx <= 4096, leaving >= 2.5 GiB free.

MODEL_PATH="${VELURA_GGUF_MODEL_PATH:-/opt/velura/models/qwen2.5-7b-instruct-q4_k_m.gguf}"
HOST="${VELURA_LLM_HOST:-0.0.0.0}"
PORT="${VELURA_LLM_PORT:-8085}"
N_CTX="${VELURA_LLM_CTX:-4096}"
MAX_VRAM_MIB=5632

if (( N_CTX > 4096 )); then
  echo "ERROR: n_ctx=${N_CTX} exceeds RTX 4060 budget (max 4096)" >&2
  exit 1
fi

if [[ ! -f "${MODEL_PATH}" ]]; then
  echo "ERROR: GGUF model not found at ${MODEL_PATH} (expected Q4_K_M 7B/8B GGUF <= 5.5 GiB VRAM)" >&2
  exit 1
fi

if command -v nvidia-smi >/dev/null 2>&1; then
  FREE_MIB=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -n1 | tr -d ' ')
  echo "Detected RTX 4060 free VRAM: ${FREE_MIB} MiB (budget cap: ${MAX_VRAM_MIB} MiB)"
  if (( FREE_MIB < 5632 )); then
    echo "WARNING: Free VRAM (${FREE_MIB} MiB) is below recommended 5632 MiB budget" >&2
  fi
fi

LLAMA_BIN="${LLAMA_SERVER_BIN:-llama-server}"
if ! command -v "${LLAMA_BIN}" >/dev/null 2>&1; then
  echo "ERROR: ${LLAMA_BIN} binary not found in PATH" >&2
  exit 1
fi

exec "${LLAMA_BIN}" \
  --model "${MODEL_PATH}" \
  --host "${HOST}" \
  --port "${PORT}" \
  --ctx-size "${N_CTX}" \
  --n-gpu-layers -1 \
  --parallel 2 \
  --flash-attn \
  --metrics
