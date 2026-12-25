#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
ENV_DIR="${1:-.runtime/target-benchmark-env}"
PYTHON_BASE="${PYTHON_BASE:-python3.12}"
"$PYTHON_BASE" -m venv "$ENV_DIR"
"$ENV_DIR/bin/python" -m pip install --upgrade pip
"$ENV_DIR/bin/python" -m pip install torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu126
"$ENV_DIR/bin/python" -m pip install -r requirements-benchmark.txt
"$ENV_DIR/bin/python" -m pip check
"$ENV_DIR/bin/python" -m scripts.target_benchmark.assets --download
printf '\nRun the benchmark with PYTHON set to the new environment interpreter.\n'
