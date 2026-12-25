#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-python}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"
"$PYTHON" -m scripts.target_benchmark.stage5 development
"$PYTHON" -m scripts.target_benchmark.stage5 evaluation
"$PYTHON" -m scripts.target_benchmark.stage5_bounded development
"$PYTHON" -m scripts.target_benchmark.stage5_bounded evaluation
"$PYTHON" -m scripts.target_benchmark.stage5_raw development
"$PYTHON" -m scripts.target_benchmark.stage5_raw evaluation
"$PYTHON" -m scripts.target_benchmark.stage5_low_vad development
"$PYTHON" -m scripts.target_benchmark.stage5_low_vad evaluation
"$PYTHON" -m scripts.target_benchmark.stage5_timing
"$PYTHON" -m scripts.target_benchmark.stage5_timing --low-vad
"$PYTHON" -m scripts.target_benchmark.stage5_analysis
"$PYTHON" -m scripts.target_benchmark.stage5_analysis --bounded
"$PYTHON" -m scripts.target_benchmark.stage5_analysis --raw
"$PYTHON" -m scripts.target_benchmark.stage5_analysis --low-vad
"$PYTHON" -m scripts.target_benchmark.stage5_mechanism
"$PYTHON" -m scripts.target_benchmark.stage5_vad_coverage
"$PYTHON" -m scripts.target_benchmark.stage5_recovery_audit
"$PYTHON" -m scripts.target_benchmark.stage5_decision
"$PYTHON" -m scripts.target_benchmark.stage5_validate
"$PYTHON" -m unittest discover -s tests -p 'test_target_benchmark*.py'
"$PYTHON" -m scripts.target_benchmark.release
