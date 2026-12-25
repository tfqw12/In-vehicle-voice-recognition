"""Validate Stage-3 provenance, task coverage, conservative outputs and public counts."""
from pathlib import Path
import csv
import hashlib
import numpy as np
import soundfile as sf
from scripts.target_benchmark.protocol import load_json,dump_json,file_hash
from scripts.target_benchmark.stage3 import inputs,check_frozen
from scripts.target_benchmark.stage2 import ROOT,score_row
from scripts.target_benchmark.analyze import metrics


def normalized_text_hash(path):
    """Portable SHA-256 for the UTF-8 source and public text artifacts."""
    return hashlib.sha256(Path(path).read_bytes().replace(b'\r\n',b'\n')).hexdigest()


def main():
    c=load_json(ROOT/'configs/target_speaker_stage3.json');base,local,public,d,x,y=inputs(c)
    check_frozen(c,local,d);selection=load_json(local/'selected.json')
    checks={}
    checks['selection_calibration_hash']=selection['calibration_predictions_sha256']==file_hash(local/'predictions_calibration.json')
    checks['selection_before_evaluation_provenance']=load_json(public/'materialization_evaluation.json')['selection_sha256']==file_hash(local/'selected.json')
    cal=load_json(local/'predictions_calibration.json')
    checks['selection_only_calibration']=all(p['session'] in c['calibration_sessions'] and p['registration']=='same_session' for p in cal)
    ev=load_json(local/'predictions_evaluation.json');tasks=load_json(local/'route_tasks_evaluation.json')
    checks['complete_unique_predictions']={p['id'] for p in ev}=={p['id'] for p in tasks} and len(ev)==len({p['id'] for p in ev})
    expected_rows=[r for r in d['rows'] if r['partition']=='evaluation']
    expected={(r['source_id'],r['registration'],s,v) for r in expected_rows for s in c['training_seeds'] for v in ('combined','window_only','segment_only')}
    checks['all_seeds_registrations_ablations']={(p['source_id'],p['registration'],p['seed'],p['variant']) for p in ev}==expected
    parents={(p['source_id'],p['registration']):p for p in load_json(ROOT/base['results_dir']/'tasks.json') if p['method']=='wesep_verify'}
    cache={};conservative=True;zero_ok=True;time_ok=True;changed=0
    for p in ev:
        key=p['source_id'],p['registration']
        if key not in cache:cache[key]=sf.read(ROOT/parents[key]['audio'],dtype='float32')[0]
        parent=cache[key];wave,rate=sf.read(ROOT/p['audio'],dtype='float32')
        if rate!=16000 or len(wave)!=len(parent):time_ok=False;continue
        conservative=conservative and bool(np.all((wave==parent)|(wave==0)))
        changed+=int(not np.array_equal(wave,parent))
        if p['zero_guard']:zero_ok=zero_ok and not bool(np.any(wave)) and p['prediction']==''
    checks['no_added_or_amplified_samples']=conservative;checks['unchanged_timebase']=time_ok;checks['exact_zero_bypass_valid']=zero_ok
    examples={e['id']:e for e in load_json(ROOT/base['data_dir']/'examples.json')}
    with (public/'summary.csv').open(encoding='utf8',newline='') as h:summary=list(csv.DictReader(h))
    counts_ok=True
    for seed in c['training_seeds']:
        method='stage3_combined_seed'+str(seed)
        rr=[score_row(p,p['prediction'],examples[p['source_id']]) for p in ev if p['seed']==seed and p['variant']=='combined' and p['registration']=='same_session' and p['kind']=='conversation']
        m=metrics(rr);stored=next(r for r in summary if r['method']==method and r['partition']=='evaluation' and r['registration']=='same_session' and r['kind']=='conversation')
        counts_ok=counts_ok and all(m[k]==int(stored[k]) for k in ('substitutions','deletions','insertions','reference_units'))
    checks['published_counts_recomputed']=counts_ok
    checks['refit_probabilities_exact']=load_json(public/'retraining_check.json')['all_exactly_equal']
    simple=load_json(local/'simple_control/all_predictions.json')
    expected_simple={(r['source_id'],r['registration']) for r in d['rows'] if r['partition']=='evaluation' or (r['partition']=='calibration' and r['registration']=='same_session')}
    checks['simple_control_complete']={(p['source_id'],p['registration']) for p in simple}==expected_simple
    simple_conservative=True
    for p in simple:
        key=p['source_id'],p['registration']
        if key not in cache:cache[key]=sf.read(ROOT/parents[key]['audio'],dtype='float32')[0]
        parent=cache[key];wave,rate=sf.read(ROOT/p['audio'],dtype='float32')
        if rate!=16000 or len(wave)!=len(parent):simple_conservative=False;continue
        simple_conservative=simple_conservative and bool(np.all((wave==parent)|(wave==0)))
    checks['simple_rule_no_added_or_amplified_samples']=simple_conservative
    with (public/'simple_control/summary.csv').open(encoding='utf8',newline='') as h:simple_summary=list(csv.DictReader(h))
    sr=next(r for r in simple_summary if r['partition']=='evaluation' and r['registration']=='same_session' and r['kind']=='conversation')
    sm=metrics([score_row(p,p['prediction'],examples[p['source_id']]) for p in simple if p['split']=='evaluation' and p['registration']=='same_session' and p['kind']=='conversation'])
    checks['simple_rule_counts_recomputed']=all(sm[k]==int(sr[k]) for k in ('reference_units','substitutions','deletions','insertions'))
    root_cache=local/'asr_cache'
    shared_ok=True
    for p in simple:
        if p.get('cache_key') and (root_cache/(p['cache_key']+'.json')).exists():
            shared_ok=shared_ok and p['prediction']==load_json(root_cache/(p['cache_key']+'.json'))['result']['text']
    checks['identical_simple_waveforms_share_frozen_text']=shared_ok
    checks['simple_rule_pair_statistics_present']=len(load_json(public/'simple_control/baseline_comparison.json'))==20
    checks['simple_rule_timing_paired']=set(r['method'] for r in load_json(public/'simple_control/end_to_end_timing.json')['summary'])=={'wesep_verify_zero_guard','cosine_run_zero_guard'}
    checks['timing_all_seeds_present']=set(r['method'] for r in load_json(public/'end_to_end_timing.json')['summary'])=={'wesep_verify_zero_guard'}|{'stage3_combined_seed'+str(s) for s in c['training_seeds']}
    result={'status':'passed' if all(checks.values()) else 'failed','checks':checks,'evaluation_predictions':len(ev),
        'calibration_trial_predictions':len(cal),'changed_waveform_tasks':changed,
        'scope':'Local artifact validation. Statistical and external-validity limitations remain in the report.'}
    dump_json(public/'validation.json',result)
    sources=['configs/target_speaker_stage3.json','docs/STAGE3_PROTOCOL.md','docs/MANUSCRIPT_EVIDENCE.md','scripts/run_target_stage3.sh','scripts/target_benchmark/stage2.py']
    sources += [p.relative_to(ROOT).as_posix() for p in (ROOT/'scripts/target_benchmark').glob('stage3*.py')]
    sources += ['tests/test_target_benchmark_stage3.py']
    artifacts={p.relative_to(ROOT).as_posix():normalized_text_hash(p) for p in sorted(public.rglob('*')) if p.is_file() and p.name!='manifest.json'}
    dump_json(public/'manifest.json',{'hash_algorithm':'SHA-256 after CRLF-to-LF text normalization','sources':{p:normalized_text_hash(ROOT/p) for p in sources},'public_artifacts':artifacts,
        'scope':'Source and text-free result hashes. Local model and data hashes are recorded in training.json.'})
    print(result)
    if result['status']!='passed':raise SystemExit(1)

if __name__=='__main__':main()
