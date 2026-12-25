#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
PYTHON="${ASR_WSL_ENV:-$HOME/.venvs/asr_interview}/bin/python"
export PYTHONUTF8=1
export USE_TF=0 USE_FLAX=0 HF_HUB_OFFLINE=1
mkdir -p results/triton
REF=results/music_snr_0_10/reference_verified.txt
if [ "${1:-}" != "--reuse-direct" ]; then
"$PYTHON" scripts/benchmark_triton_asr.py direct --reference-file "$REF" --repeats 3 --output results/triton/direct > results/triton/direct.log 2>&1
"$PYTHON" scripts/benchmark_triton_asr.py direct --manifest data/fleurs_bilingual_200/triton_smoke.jsonl --repeats 1 --output results/triton/smoke_direct > results/triton/smoke_direct.log 2>&1
fi
bash deployment/triton/start_server.sh > results/triton/server.log 2>&1 &
SERVER_PID=$!
export ASR_TRITON_SERVER_PID="$SERVER_PID"
echo "$SERVER_PID" > results/triton/server.pid
trap 'kill "$SERVER_PID" 2>/dev/null || true; wait "$SERVER_PID" 2>/dev/null || true' EXIT
"$PYTHON" - <<'PY'
import os, time, urllib.request
for attempt in range(180):
    if not os.path.exists("/proc/" + os.environ["ASR_TRITON_SERVER_PID"]):
        raise RuntimeError("Triton exited during startup; inspect results/triton/server.log")
    try:
        with urllib.request.urlopen('http://127.0.0.1:8010/v2/models/qwen_asr/ready', timeout=2) as response:
            if response.status == 200:
                print('TRITON_READY', flush=True)
                break
    except Exception:
        time.sleep(1)
else:
    raise RuntimeError('Triton model readiness timed out; inspect results/triton/server.log')
PY
for C in 1 4; do
  "$PYTHON" scripts/benchmark_triton_asr.py client --reference-file "$REF" --repeats 3 --concurrency "$C" --output "results/triton/client_c$C" > "results/triton/client_c$C.log" 2>&1
done
"$PYTHON" scripts/benchmark_triton_asr.py client --manifest data/fleurs_bilingual_200/triton_smoke.jsonl --repeats 1 --concurrency 4 --output results/triton/smoke_client > results/triton/smoke_client.log 2>&1
"$PYTHON" scripts/score_extended.py --reports results/triton/smoke_direct/report.json results/triton/smoke_client/report.json --output results/triton/smoke_quality.json
"$PYTHON" scripts/summarize_triton_asr.py --reports results/triton/direct/report.json results/triton/client_c1/report.json results/triton/client_c4/report.json
"$PYTHON" scripts/score_extended.py --reports results/triton/direct/report.json results/triton/client_c1/report.json results/triton/client_c4/report.json --terms-file data/domain_terms_personal.json --output results/triton/quality.json
