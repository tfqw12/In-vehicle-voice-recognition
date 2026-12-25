#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PYTHON="${PYTHON:-python}"
"$PYTHON" -m scripts.target_benchmark.assets
"$PYTHON" -m scripts.target_benchmark.prepare
"$PYTHON" -m scripts.target_benchmark.audit --check-archive
"$PYTHON" -m scripts.target_benchmark.frontends
"$PYTHON" -m scripts.target_benchmark.run --batch-size 4
"$PYTHON" -m scripts.target_benchmark.analyze
"$PYTHON" -m scripts.target_benchmark.timing --items 12
"$PYTHON" -m scripts.target_benchmark.release
