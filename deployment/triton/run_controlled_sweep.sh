#!/usr/bin/env bash
# Reproduce the controlled latency comparison in WSL, leaving past reports in place.
set -euo pipefail
cd "$(dirname "$0")/../.."
PYTHON="${ASR_WSL_ENV:-$HOME/.venvs/asr_interview}/bin/python"
export PYTHONUTF8=1
out="results/triton/controlled_$(date +%Y%m%d_%H%M%S)"
mkdir "$out"
echo "OUTPUT $out"
"$PYTHON" - "$out" <<'PY'
import json
from pathlib import Path
import sys
from scripts.prepare_bilingual import sha256

folder = Path('data/fleurs_bilingual_200')
items = [json.loads(line) for line in (folder/'manifest.jsonl').read_text().splitlines()]
lengths = {x['id']: x['seconds'] for x in json.loads((folder/'metadata.json').read_text())['items']}
with (Path(sys.argv[1])/'subset.jsonl').open('x') as f:
    for language in ['Chinese', 'English']:
        ids = [x['source_id'] for x in items if x['language']==language and x['condition']=='clean']
        ids.sort(key=lengths.get)
        if len(ids) != 100:
            raise ValueError('Expected the bilingual 200 manifest')
        for index in (0, 19, 39, 59, 79, 99):
            group = [x for x in items if x['source_id']==ids[index]]
            if {x['condition'] for x in group} != {'clean', 'english_sir5', 'chinese_sir5'}:
                raise ValueError('Missing condition')
            for item in group:
                audio = folder/item['audio']
                if sha256(audio) != item['audio_sha256']:
                    raise ValueError(f'Audio changed: {audio}')
                f.write(json.dumps(dict(item, audio='../../../'+str(audio)), ensure_ascii=False)+'\n')
PY
"$PYTHON" scripts/benchmark_triton_asr.py direct --manifest "$out/subset.jsonl" --repeats 1 --output "$out/subset_direct" > "$out/subset_direct.log"
"$PYTHON" scripts/sweep_triton_asr.py --output "$out" --quality-manifest "$out/subset.jsonl" "$@" | tee "$out/run.log"
"$PYTHON" scripts/sweep_triton_asr.py --output "$out" --add-quality-checks 2 6 | tee "$out/extra.log"
"$PYTHON" scripts/summarize_triton_sweep.py --output "$out"
