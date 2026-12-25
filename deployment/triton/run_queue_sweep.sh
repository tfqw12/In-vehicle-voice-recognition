#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
PYTHON="${ASR_WSL_ENV:-$HOME/.venvs/asr_interview}/bin/python"
export PYTHONUTF8=1
CONFIG=deployment/triton/model_repository/qwen_asr/config.pbtxt
cp deployment/triton/configs/qwen_asr_20ms.pbtxt "$CONFIG"
SERVER_PID=
cleanup() {
  if [ -n "$SERVER_PID" ]; then
    kill "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
  fi
  cp deployment/triton/configs/qwen_asr_2ms.pbtxt "$CONFIG"
}
trap cleanup EXIT
bash deployment/triton/start_server.sh > results/triton/server_q20ms.log 2>&1 &
SERVER_PID=$!
export ASR_TRITON_SERVER_PID="$SERVER_PID"
"$PYTHON" - <<'PY'
import os,time,urllib.request
for _ in range(180):
    if not os.path.exists('/proc/'+os.environ['ASR_TRITON_SERVER_PID']):
        raise RuntimeError('Triton exited while loading the queue-sweep configuration')
    try:
        with urllib.request.urlopen('http://127.0.0.1:8010/v2/models/qwen_asr/ready',timeout=2) as response:
            if response.status==200:break
    except Exception:time.sleep(1)
else:raise RuntimeError('Triton readiness timed out')
PY
"$PYTHON" scripts/benchmark_triton_asr.py client --reference-file results/music_snr_0_10/reference_verified.txt --repeats 3 --concurrency 4 --label triton_c4_q20ms --output results/triton/client_c4_q20ms > results/triton/client_c4_q20ms.log 2>&1
"$PYTHON" scripts/summarize_triton_asr.py --reports results/triton/direct/report.json results/triton/client_c1/report.json results/triton/client_c4/report.json results/triton/client_c4_q20ms/report.json
"$PYTHON" scripts/score_extended.py --reports results/triton/direct/report.json results/triton/client_c1/report.json results/triton/client_c4/report.json results/triton/client_c4_q20ms/report.json --terms-file data/domain_terms_personal.json --output results/triton/quality.json
