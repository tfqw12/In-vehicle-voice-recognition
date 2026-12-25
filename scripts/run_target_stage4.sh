#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-python}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"
"$PYTHON" -m scripts.target_benchmark.stage4 development
"$PYTHON" -m scripts.target_benchmark.stage4 select
"$PYTHON" -m scripts.target_benchmark.stage4 evaluation
"$PYTHON" -m scripts.target_benchmark.stage4_timing
"$PYTHON" -m scripts.target_benchmark.stage4_analysis
"$PYTHON" -m scripts.target_benchmark.stage4_soft development
"$PYTHON" -m scripts.target_benchmark.stage4_soft_rescue
"$PYTHON" -m scripts.target_benchmark.stage4_soft evaluation
"$PYTHON" -m scripts.target_benchmark.stage4_soft_analysis
"$PYTHON" -m scripts.target_benchmark.stage4_validate
"$PYTHON" -m unittest discover -s tests -p 'test_target_benchmark*.py'
"$PYTHON" -m scripts.target_benchmark.release
