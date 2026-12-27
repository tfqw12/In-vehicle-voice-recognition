"""Merge full-pair held-out results with the frozen one-target enrollment challenge.

Reports target-present S/D/I and same-enrollment target-absent rates over all
individually eligible participant-sessions. Uses session-cluster bootstrap and
publishes aggregate-only results.
"""
from __future__ import annotations
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
LOCAL = ROOT / 'results/local/target_speaker_v1/stage7'
PUBLIC = ROOT / 'results/public/target_speaker_v1/stage7'
METHODS = ('hard_025', 'raw_all_03', 'raw_all_03_presence_gate')
REPS = 50_000
SEED = 20261226


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def percentile(values):
    return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]


def build_rows():
    rows = []
    for split in ('Eval1', 'Eval2'):
        d = load(LOCAL / split.lower() / f'results_{split.lower()}.json')
        rows.extend({**r, 'split': split} for r in d['rows'] if r['registration'] == 'same_session')
    d = load(LOCAL / 'enrollment_challenge/results.json')
    task_manifest = load(LOCAL / 'enrollment_challenge/tasks.json')
    public_challenge = load(PUBLIC / 'enrollment_challenge_summary.json')
    if len(d['rows']) != len(task_manifest) * len(METHODS):
        raise ValueError('Incomplete enrollment challenge rows')
    if d['signature'] != public_challenge['source_signature'] or public_challenge['task_manifest_sha256'] != hashlib.sha256((LOCAL/'enrollment_challenge/tasks.json').read_bytes()).hexdigest():
        raise ValueError('Enrollment challenge provenance mismatch')
    rows.extend(d['rows'])
    expected = set(METHODS)
    keys = defaultdict(set)
    for r in rows:
        if r['method'] in expected:
            keys[(r['split'], r['source_id'])].add(r['method'])
    if not all(v == expected for v in keys.values()):
        raise ValueError('Every included task must have all three frozen methods')
    return rows


def grouped(rows, kind):
    out = defaultdict(lambda: defaultdict(lambda: {'chars': 0, 'errors': 0, 'nonempty': 0, 'tasks': 0, 's': 0, 'd': 0, 'i': 0}))
    for r in rows:
        if r['kind'] != kind:
            continue
        a = out[(r['split'], r['session'])][r['method']]
        a['tasks'] += 1
        a['chars'] += int(r['reference_units'])
        a['errors'] += int(r['errors'])
        a['s'] += int(r['substitutions'])
        a['d'] += int(r['deletions'])
        a['i'] += int(r['insertions'])
        a['nonempty'] += int(int(r['hypothesis_units']) > 0)
    return out


def bootstrap(cells, kind, method_a, method_b):
    rng = np.random.default_rng(SEED)
    by_split = {}
    for split in ('Eval1', 'Eval2'):
        sessions = sorted(sid for s, sid in cells if s == split)
        if len(sessions) != (18 if split == 'Eval1' else 18):
            raise ValueError(f'Expected all 18 {split} sessions, found {len(sessions)}')
        if kind == 'conversation':
            mat = np.array([[[cells[(split,sid)][m]['errors'], cells[(split,sid)][m]['chars']] for m in (method_a,method_b)] for sid in sessions], dtype=float)
            ix = rng.integers(0, len(sessions), size=(REPS, len(sessions)))
            sums = mat[ix].sum(axis=1)
            rates = 100 * sums[:,:,0] / sums[:,:,1]
            diff = rates[:,1] - rates[:,0]
            by_split[split] = percentile(diff)
        else:
            mat = np.array([[[cells[(split,sid)][m]['nonempty'], cells[(split,sid)][m]['tasks']] for m in (method_a,method_b)] for sid in sessions], dtype=float)
            ix = rng.integers(0, len(sessions), size=(REPS, len(sessions)))
            sums = mat[ix].sum(axis=1)
            rates = 100 * sums[:,:,0] / sums[:,:,1]
            by_split[split] = percentile(rates[:,1]-rates[:,0])
    # Stratified pooled contrast: sum the two independently bootstrapped sets.
    if kind == 'conversation':
        rng = np.random.default_rng(SEED + 1)
        arrays=[]
        for split in ('Eval1','Eval2'):
            sessions=sorted(sid for s,sid in cells if s==split)
            mat=np.array([[[cells[(split,sid)][m]['errors'],cells[(split,sid)][m]['chars']] for m in (method_a,method_b)] for sid in sessions],float)
            ix=rng.integers(0,len(sessions),size=(REPS,len(sessions)))
            arrays.append(mat[ix].sum(axis=1))
        sums=arrays[0]+arrays[1]
        rates=100*sums[:,:,0]/sums[:,:,1]
        pooled=percentile(rates[:,1]-rates[:,0])
    else:
        rng=np.random.default_rng(SEED+1)
        arrays=[]
        for split in ('Eval1','Eval2'):
            sessions=sorted(sid for s,sid in cells if s==split)
            mat=np.array([[[cells[(split,sid)][m]['nonempty'],cells[(split,sid)][m]['tasks']] for m in (method_a,method_b)] for sid in sessions],float)
            ix=rng.integers(0,len(sessions),size=(REPS,len(sessions)))
            arrays.append(mat[ix].sum(axis=1))
        sums=arrays[0]+arrays[1]
        rates=100*sums[:,:,0]/sums[:,:,1]
        pooled=percentile(rates[:,1]-rates[:,0])
    return {'Eval1':by_split['Eval1'],'Eval2':by_split['Eval2'],'pooled':pooled}


def main():
    rows = build_rows()
    present = grouped(rows, 'conversation')
    absent = grouped(rows, 'target_absent')
    if len(present) != 36 or len(absent) != 36:
        raise ValueError('Expected task-bearing coverage in all 36 sessions')
    order = (('hard_025','raw_all_03'),('raw_all_03','raw_all_03_presence_gate'))
    contrasts = {}
    for a,b in order:
        diffs={}
        for (split,sid),methods in present.items():
            ca,cb=methods[a],methods[b]
            diffs[(split,sid)] = 100*(cb['errors']/cb['chars']-ca['errors']/ca['chars'])
        direction={}
        for split in ('Eval1','Eval2','Eval1+Eval2'):
            vals=[v for (s,_),v in diffs.items() if split=='Eval1+Eval2' or s==split]
            direction[split]={'lower_CER_with_method_b':sum(v< -1e-12 for v in vals),'tie':sum(abs(v)<=1e-12 for v in vals),'higher_CER_with_method_b':sum(v>1e-12 for v in vals)}
        contrasts[f'{a}_to_{b}']={'target_present_cer_difference_ci95_pp':bootstrap(present,'conversation',a,b),'session_direction':direction}
    summary=[]
    for split in ('Eval1','Eval2','Eval1+Eval2'):
        selected=[r for r in rows if r['kind']=='conversation' and (split=='Eval1+Eval2' or r['split']==split)]
        for method in METHODS:
            group=[r for r in selected if r['method']==method]
            chars=sum(int(r['reference_units']) for r in group)
            errors=sum(int(r['errors']) for r in group)
            summary.append({'split':split,'method':method,'participant_sessions':len({(r['split'],r['session']) for r in group}),
                'target_present_tasks':len(group),'target_characters':chars,'substitutions':sum(int(r['substitutions']) for r in group),
                'deletions':sum(int(r['deletions']) for r in group),'insertions':sum(int(r['insertions']) for r in group),
                'cer_percent':100*errors/chars})
        empty=[r for r in rows if r['kind']=='target_absent' and (split=='Eval1+Eval2' or r['split']==split)]
        for method in ('raw_all_03','raw_all_03_presence_gate'):
            group=[r for r in empty if r['method']==method]
            summary.append({'split':split,'method':method,'participant_sessions':len({(r['split'],r['session']) for r in group}),
                'target_absent_tasks':len(group),'nonempty_tasks':sum(int(r['hypothesis_units'])>0 for r in group),
                'nonempty_rate_percent':100*sum(int(r['hypothesis_units'])>0 for r in group)/len(group),
                'output_characters':sum(int(r['hypothesis_units']) for r in group)})
    absent_effect={}
    for a,b in order:
        absent_effect[f'{a}_to_{b}']=bootstrap(absent,'target_absent',a,b)
    coverage={'official_sessions':36,'sessions_with_at_least_one_eligible_target':36,'full_pair_eligible_sessions':25,
        'participant_sessions_total':72,'participant_sessions_with_enrollment':61,'participant_sessions_without_enrollment':11,
        'challenge_added_eligible_targets':11,'challenge_target_present_tasks':88,'challenge_target_absent_tasks':20}
    report={'protocol':'Frozen Stage 7 hard-0.25, raw-mixture fallback and activity-gate policies. Full-pair eligible results are combined with individually eligible targets from the eleven previously pair-excluded sessions. Same-session registration only.',
        'coverage':coverage,'bootstrap':{'unit':'session, sampled with replacement within Eval1 and Eval2','replicates':REPS,'seed':SEED,'ci':'percentile 95%','paired':True},
        'summary':summary,'target_present_contrasts':contrasts,'target_absent_contrasts':absent_effect,
        'scope':'Participant-session conditional performance across all 61 targets with eligible enrollment. Eleven participant-sessions are recorded as enrollment-coverage failures.',
        'public_rows_exclude_session_ids_and_text':True}
    PUBLIC.mkdir(parents=True,exist_ok=True)
    path=PUBLIC/'enrollment_challenge_combined_coverage.json'
    path.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    with (PUBLIC/'enrollment_challenge_combined_coverage.csv').open('w',newline='',encoding='utf-8') as f:
        fields=sorted({k for row in summary for k in row})
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(summary)
    print(json.dumps(report,ensure_ascii=False,indent=2))

if __name__=='__main__':
    main()
