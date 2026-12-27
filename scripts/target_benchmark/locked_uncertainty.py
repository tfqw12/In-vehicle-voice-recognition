"""Create aggregate paired session-bootstrap intervals for frozen Stage-7 outputs.

This script reads existing local result summaries and writes counts, rates and
intervals only. It never changes task manifests, hypotheses, thresholds or
frozen evaluation outputs.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
LOCAL=ROOT/'results/local/target_speaker_v1/stage7'
PUBLIC=ROOT/'results/public/target_speaker_v1/stage7'
METHODS=('raw_all_03','raw_all_03_presence_gate')
REPLICATES=50_000
SEED=20_261_226


def load_split(name: str) -> dict:
    path=LOCAL/name/f'results_{name}.json'
    return json.loads(path.read_text(encoding='utf-8'))


def paired_maps(rows, kind, registration):
    selected=[r for r in rows if r['kind']==kind and r['registration']==registration
              and r['method'] in METHODS]
    maps={m:{r['source_id']:r for r in selected if r['method']==m} for m in METHODS}
    if set(maps[METHODS[0]]) != set(maps[METHODS[1]]):
        raise ValueError(f'Unpaired rows for {kind}/{registration}')
    return maps


def session_clusters(datasets, kind, registration):
    output={}
    for split,obj in datasets.items():
        rows=[r for r in obj['rows'] if r['kind']==kind and r['registration']==registration
              and r['method'] in METHODS]
        clusters=[]
        for session in sorted({r['session'] for r in rows}):
            maps=paired_maps([r for r in rows if r['session']==session],kind,registration)
            keys=sorted(maps[METHODS[0]])
            if kind=='conversation':
                raw_errors=sum(maps[METHODS[0]][k]['errors'] for k in keys)
                gate_errors=sum(maps[METHODS[1]][k]['errors'] for k in keys)
                raw_ref=sum(maps[METHODS[0]][k]['reference_units'] for k in keys)
                gate_ref=sum(maps[METHODS[1]][k]['reference_units'] for k in keys)
                if raw_ref != gate_ref: raise ValueError('Paired reference totals differ')
                clusters.append({'raw_errors':raw_errors,'gate_errors':gate_errors,
                                 'reference_units':raw_ref,'tasks':len(keys)})
            else:
                raw_nonempty=sum(maps[METHODS[0]][k]['hypothesis_units']>0 for k in keys)
                gate_nonempty=sum(maps[METHODS[1]][k]['hypothesis_units']>0 for k in keys)
                raw_units=sum(maps[METHODS[0]][k]['hypothesis_units'] for k in keys)
                gate_units=sum(maps[METHODS[1]][k]['hypothesis_units'] for k in keys)
                raw_only=sum(maps[METHODS[0]][k]['hypothesis_units']>0 and
                             maps[METHODS[1]][k]['hypothesis_units']==0 for k in keys)
                gate_only=sum(maps[METHODS[1]][k]['hypothesis_units']>0 and
                             maps[METHODS[0]][k]['hypothesis_units']==0 for k in keys)
                clusters.append({'raw_nonempty':raw_nonempty,'gate_nonempty':gate_nonempty,
                                 'raw_units':raw_units,'gate_units':gate_units,
                                 'raw_only':raw_only,'gate_only':gate_only,'tasks':len(keys)})
        output[split]=clusters
    return output


def bootstrap_difference(clusters, kind, rng):
    draws=np.empty(REPLICATES,dtype=np.float64)
    n_by_set={name:len(items) for name,items in clusters.items()}
    if not all(n>0 for n in n_by_set.values()): raise ValueError('Missing session clusters')
    for rep in range(REPLICATES):
        sums={'raw':0,'gate':0,'denom':0}
        for split,items in clusters.items():
            indices=rng.integers(0,len(items),size=len(items))
            for i in indices:
                row=items[int(i)]
                if kind=='conversation':
                    sums['raw']+=row['raw_errors']
                    sums['gate']+=row['gate_errors']
                    sums['denom']+=row['reference_units']
                else:
                    sums['raw']+=row['raw_nonempty']
                    sums['gate']+=row['gate_nonempty']
                    sums['denom']+=row['tasks']
        draws[rep]=(sums['gate']-sums['raw'])/sums['denom']*100
    return [float(v) for v in np.quantile(draws,[.025,.975])]


def aggregate(clusters, kind):
    sums={}
    per_set={}
    for split,items in clusters.items():
        item_sums={k:sum(row[k] for row in items) for k in items[0]}
        per_set[split]=item_sums
        for key,value in item_sums.items(): sums[key]=sums.get(key,0)+value
    n=sums['tasks']
    if kind=='conversation':
        raw=100*sums['raw_errors']/sums['reference_units']
        gate=100*sums['gate_errors']/sums['reference_units']
        summary={'tasks':n,'reference_characters':sums['reference_units'],
                 'raw_cer_percent':raw,'activity_gate_cer_percent':gate,
                 'gate_minus_raw_percentage_points':gate-raw,
                 'session_bootstrap_95_percent_interval':bootstrap_difference(
                     clusters,kind,np.random.default_rng(SEED)),
                 'sessions_by_set':{k:len(v) for k,v in clusters.items()}}
    else:
        raw=100*sums['raw_nonempty']/n
        gate=100*sums['gate_nonempty']/n
        summary={'controls':n,'raw_nonempty':sums['raw_nonempty'],
                 'activity_gate_nonempty':sums['gate_nonempty'],
                 'raw_output_units':sums['raw_units'],
                 'activity_gate_output_units':sums['gate_units'],
                 'raw_only_nonempty':sums['raw_only'],
                 'activity_gate_only_nonempty':sums['gate_only'],
                 'raw_nonempty_percent':raw,'activity_gate_nonempty_percent':gate,
                 'gate_minus_raw_percentage_points':gate-raw,
                 'session_bootstrap_95_percent_interval':bootstrap_difference(
                     clusters,kind,np.random.default_rng(SEED)),
                 'sessions_by_set':{k:len(v) for k,v in clusters.items()},
                 'by_set':{split:{
                     'controls':vals['tasks'],
                     'raw_nonempty':vals['raw_nonempty'],
                     'activity_gate_nonempty':vals['gate_nonempty'],
                     'raw_output_units':vals['raw_units'],
                     'activity_gate_output_units':vals['gate_units']}
                     for split,vals in per_set.items()}}
    return summary


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_public_totals(datasets):
    for split in ('eval1','eval2'):
        rows=list(__import__('csv').DictReader(
            (PUBLIC/f'{split}_summary.csv').read_text(encoding='utf-8-sig').splitlines()))
        index={(r['method'],r['kind'],r['registration']):r for r in rows}
        for method in METHODS:
            for kind,registration in (('conversation','same_session'),
                                      ('target_absent','same_session'),
                                      ('target_absent','wrong_speaker')):
                report=index[(method,kind,registration)]
                local=[r for r in datasets[split]['rows'] if r['method']==method and
                       r['kind']==kind and r['registration']==registration]
                if int(report['tasks']) != len(local): raise ValueError('Task total mismatch')
                if kind=='conversation':
                    fields=('reference_units','substitutions','deletions','insertions')
                    for field in fields:
                        if sum(int(r[field]) for r in local) != int(report[field]):
                            raise ValueError(f'Public/local mismatch: {split}/{method}/{field}')
                else:
                    nonempty=sum(r['hypothesis_units']>0 for r in local)
                    units=sum(r['hypothesis_units'] for r in local)
                    if nonempty != round(float(report['empty_ref_nonempty_rate'])*len(local)):
                        raise ValueError('Public/local nonempty count mismatch')
                    if units != int(report.get('empty_ref_output_units',report.get('output_units_on_empty_ref'))):
                        raise ValueError('Public/local output-unit mismatch')


def main():
    datasets={name:load_split(name) for name in ('eval1','eval2')}
    validate_public_totals(datasets)
    result={
        'analysis':'paired session bootstrap on existing locked Stage-7 outputs',
        'frozen_outputs_modified':False,
        'resampling':'sample retained sessions with replacement within Eval1 and Eval2 separately; preserve paired method outputs within each session',
        'replicates':REPLICATES,
        'seed':SEED,
        'confidence_interval':'percentile 95 percent interval',
        'comparisons':{
            'target_present_same_session':aggregate(
                session_clusters(datasets,'conversation','same_session'),'conversation'),
            'target_absent_same_session':aggregate(
                session_clusters(datasets,'target_absent','same_session'),'target_absent'),
            'target_absent_wrong_speaker':aggregate(
                session_clusters(datasets,'target_absent','wrong_speaker'),'target_absent')}
    }
    result['input_sha256']={name:sha256(LOCAL/name/f'results_{name}.json')
                            for name in ('eval1','eval2')}
    PUBLIC.mkdir(parents=True,exist_ok=True)
    target=PUBLIC/'locked_paired_uncertainty.json'
    target.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))
    print(f'Wrote aggregate-only report to {target.relative_to(ROOT)}')


if __name__=='__main__':
    main()
