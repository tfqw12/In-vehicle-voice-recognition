"""Export only edit counts and anonymous group labels for paired reanalysis."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
LOCAL = ROOT/'results/local/target_speaker_v1/stage7'
BASE = ROOT/'results/public/target_speaker_v1/stage7'
OUT = BASE/'revision'
METHODS = {'hard_025':'hard','raw_all_03':'fallback','raw_all_03_presence_gate':'gate'}
FIELDS = {'substitutions':'s','deletions':'d','insertions':'i','hypothesis_units':'output_units'}


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def export():
    with (OUT/'sessions.csv').open(encoding='utf-8') as f:
        pairs = {r['session']:r['pair'] for r in csv.DictReader(f)}
    rng = np.random.default_rng(1560)
    output = []
    for split in ('Eval1','Eval2'):
        folder = LOCAL/split.lower()
        tasks = read(folder/'tasks.json')
        data = read(folder/f'results_{split.lower()}.json')['rows']
        index = {(r['source_id'],r['registration'],r['method']):r for r in data}
        assert len(index)==len(data)==len(tasks)*6
        for j, sid in enumerate(sorted({t['session'] for t in tasks}),1):
            label = f'{split}-{j:02d}'
            sub = [t for t in tasks if t['session']==sid]
            order = rng.permutation(8)
            for k, pos in enumerate(rng.permutation(len(sub)),1):
                t = sub[pos]
                for reg in ('same_session','wrong_speaker'):
                    row = dict(split=split, session=label, pair=pairs[label], task=k,
                               window=int(order[t['index']])+1 if t['kind']=='conversation' else '',
                               kind=t['kind'], registration=reg)
                    for m, prefix in METHODS.items():
                        r = index[t['source_id'],reg,m]
                        assert r['reference_units']==row.setdefault('chars', r['reference_units'])
                        assert r['errors']==sum(r[key] for key in ('substitutions','deletions','insertions'))
                        row.update({prefix+'_'+key:r[name] for name,key in FIELDS.items()})
                    if row['kind']=='target_absent':
                        assert row['chars']==0
                    output.append(row)
    assert len(output)==994
    with (OUT/'paired_edits.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(output[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(output)


if __name__=='__main__':
    export()
