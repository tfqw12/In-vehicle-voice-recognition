#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-python}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"
"$PYTHON" -m scripts.target_benchmark.stage2 all
"$PYTHON" -m scripts.target_benchmark.stage2_vad_sensitivity
"$PYTHON" -m scripts.target_benchmark.stage2_gain_baseline all --device cpu
"$PYTHON" -m scripts.target_benchmark.stage2 report
"$PYTHON" -m scripts.target_benchmark.stage2_diagnostics
"$PYTHON" -m scripts.target_benchmark.stage2_timing --items 12
"$PYTHON" -m scripts.target_benchmark.stage2_combined_routes
"$PYTHON" -m scripts.target_benchmark.stage2_figures
"$PYTHON" -m scripts.target_benchmark.stage2_writeup
"$PYTHON" -m unittest discover -s tests -p 'test_target_benchmark*.py'
"$PYTHON" -m unittest discover -s tests -p 'test_metrics.py'
"$PYTHON" -m scripts.target_benchmark.stage2_validate
"$PYTHON" -m scripts.target_benchmark.stage2_manifest
"$PYTHON" -m scripts.target_benchmark.release
