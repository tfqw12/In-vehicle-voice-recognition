#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
LAB_ROOT="$ROOT/../triton"
source "$LAB_ROOT/scripts/env.sh"
ENV_DIR="${ASR_WSL_ENV:-$HOME/.venvs/asr_interview}"
export PATH="$ENV_DIR/bin:$PATH"
export ASR_PROJECT_ROOT="$ROOT"
export PYTHONUTF8=1
export PYTHONFAULTHANDLER=1
export PYTHONHOME="${ASR_TRITON_PYTHON_HOME:-$HOME/.local/share/asr_triton_python_conda}"
export PYTHONPATH="$ENV_DIR/lib/python3.12/site-packages:$PYTHONHOME/lib/python3.12/lib-dynload:$ROOT"
export LD_LIBRARY_PATH="$PYTHONHOME/lib:$LD_LIBRARY_PATH"
if [ ! -d "$PYTHONHOME/lib/python3.12/lib-dynload" ]; then
  echo "Compatible CPython 3.12.13 standard library is missing" >&2
  exit 1
fi
exec "$LAB_ROOT/.runtime/server/tritonserver/bin/tritonserver" \
  --model-repository="${ASR_MODEL_REPOSITORY:-$ROOT/deployment/triton/model_repository}" \
  --backend-directory="$LAB_ROOT/.runtime/server/tritonserver/backends" \
  --disable-auto-complete-config \
  --backend-config=python,stub-timeout-seconds=120 \
  --http-address=127.0.0.1 --grpc-address=127.0.0.1 --metrics-address=127.0.0.1 \
  --http-port=8010 --grpc-port=8011 --metrics-port=8012 \
  --allow-gpu-metrics=false --pinned-memory-pool-byte-size=0 \
  --cuda-memory-pool-byte-size=0:0 "$@"
