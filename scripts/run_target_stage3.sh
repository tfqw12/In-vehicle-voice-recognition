#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-python}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"
"$PYTHON" -m scripts.target_benchmark.stage3 all
"$PYTHON" -m scripts.target_benchmark.stage3_retrain
"$PYTHON" -m scripts.target_benchmark.stage3_controls
"$PYTHON" -m scripts.target_benchmark.stage3_timing --items 12
"$PYTHON" -m scripts.target_benchmark.stage3_simple
"$PYTHON" -m scripts.target_benchmark.stage3_simple_analysis
"$PYTHON" -m scripts.target_benchmark.stage3_simple_timing
"$PYTHON" -m scripts.target_benchmark.stage3_writeup
"$PYTHON" -m scripts.target_benchmark.stage3_validate
"$PYTHON" -m unittest discover -s tests -p 'test_target_benchmark*.py'
"$PYTHON" -m scripts.target_benchmark.release
