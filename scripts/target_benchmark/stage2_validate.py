"""Validate frozen Stage-2 artifacts and run the public CPU regression suite."""
import csv
from pathlib import Path
import subprocess
import sys
import numpy as np
from scripts.target_benchmark.protocol import load_json,dump_json,file_hash
from scripts.target_benchmark.stage2 import ROOT,paths


def run(config):
    base,local,public=paths(config);checks=[]
    frozen=load_json(local/'frozen.json')
    if frozen['models_sha256']!=file_hash(local/'models.joblib'):raise ValueError('Model file differs from frozen hash')
    checks.append('Frozen local model hash matches')
    for folder in (local,local/'gain_baseline'):
        tasks=load_json(folder/'tasks.json');predictions=load_json(folder/'predictions.json')
        if {t['id'] for t in tasks}!={p['id'] for p in predictions}:raise ValueError('Missing prediction tasks')
        if len(tasks)!=len({t['id'] for t in tasks}):raise ValueError('Duplicate task ID')
        checks.append(f'Complete unique task coverage {len(tasks)}')
    with (public/'summary.csv').open(encoding='utf8',newline='') as f:summary=list(csv.DictReader(f))
    for r in summary:
        if int(r['errors'])!=sum(int(r[k]) for k in ('substitutions','deletions','insertions')):raise ValueError('S/D/I count conservation failed')
        if r['cer'] and not np.isclose(float(r['cer']),int(r['errors'])/int(r['reference_units'])):raise ValueError('CER denominator mismatch')
    checks.append('All summary S/D/I and CER totals agree')
    for p in ('evaluation','internal_eval1','internal_eval2'):
        selected=[r for r in summary if r['partition']==p and r['kind']=='conversation' and r['registration']=='same_session']
        n={int(r['n']) for r in selected};den={int(r['reference_units']) for r in selected}
        if len(n)!=1 or len(den)!=1:raise ValueError('Unpaired method comparison')
    checks.append('Main method comparisons share task counts and reference denominators')
    for name in ('per_task_metrics.csv','utterance_sdi.csv','sir_overlap_strata.csv','routing_energy.csv',
                 'presence_controls.csv','activity_controls.csv','matched_registration.csv','training_seed_sensitivity.csv'):
        if not (public/name).exists():raise ValueError(f'Missing diagnostics {name}')
    checks.append('Requested diagnostics exist')
    tests=[]
    for pattern in ('test_target_benchmark*.py','test_metrics.py'):
        result=subprocess.run([sys.executable,'-m','unittest','discover','-s','tests','-p',pattern],cwd=ROOT,
            capture_output=True,text=True)
        print(result.stdout+result.stderr,flush=True)
        tests.append({'pattern':pattern,'returncode':result.returncode,'output':(result.stdout+result.stderr).strip()})
        if result.returncode:raise ValueError('CPU test suite failed')
    dump_json(public/'validation.json',{'status':'passed','checks':checks,'cpu_test_runs':tests,
        'scope':'Public CPU regression suite and completed local artifact consistency checks.',
        'source_sha256':file_hash(Path(__file__))})
    print('ARTIFACT VALIDATION PASSED')

if __name__=='__main__':run(load_json(ROOT/'configs/target_speaker_stage2.json'))
