#!/usr/bin/env bash
set -euo pipefail
export PIP_DISABLE_PIP_VERSION_CHECK=1
export PIP_NO_INPUT=1
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
ENV_DIR="${ASR_WSL_ENV:-$HOME/.venvs/asr_interview}"
mkdir -p "$ROOT/results/triton"
if [ ! -x "$ENV_DIR/bin/python" ]; then
  python3 -m venv --without-pip "$ENV_DIR"
fi
PIP_WHEEL=$(find "$ROOT/../triton/.runtime/wheels" -name 'pip-*.whl' -print -quit)
PYTHONPATH="$PIP_WHEEL" "$ENV_DIR/bin/python" -m pip install --no-index --find-links "$ROOT/../triton/.runtime/wheels" pip
"$ENV_DIR/bin/python" -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu126 > "$ROOT/results/triton/wsl_torch_install.log" 2>&1
"$ENV_DIR/bin/python" -m pip install --index-url https://mirrors.ustc.edu.cn/pypi/simple/ --timeout 30 --retries 2 -r "$ROOT/requirements.txt" 'tritonclient[http,grpc]==2.73.0' 'zstandard==0.25.0' > "$ROOT/results/triton/wsl_asr_install.log" 2>&1
"$ENV_DIR/bin/python" "$ROOT/scripts/prepare_triton_python.py" --prefix "${ASR_TRITON_PYTHON_HOME:-$HOME/.local/share/asr_triton_python_conda}"
"$ENV_DIR/bin/python" -m pip freeze > "$ROOT/results/triton/wsl_requirements_resolved.txt"
"$ENV_DIR/bin/python" -c 'import torch, transformers; print(torch.__version__, transformers.__version__, torch.cuda.is_available())'
