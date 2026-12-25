"""Validate frozen development choice, coverage, waveform routing and public tables."""
from collections import defaultdict
import numpy as np
import soundfile as sf
from scripts.target_benchmark.protocol import load_json,dump_json,file_hash
from scripts.target_benchmark.stage2 import ROOT,score_row
from scripts.target_benchmark.stage4 import CONFIG,inputs,provenance,route_intervals,selected_candidates
from scripts.target_benchmark.stage4_analysis import read_csv
from scripts.target_benchmark.stage3_validate import normalized_text_hash
from scripts.target_benchmark.analyze import metrics


def main():
    c=load_json(ROOT/CONFIG);base,local,public,d,x=inputs(c);checks={}
    selected=load_json(local/'selected.json');pv=provenance(c,d)
    checks['frozen_provenance']=selected['provenance']==pv==load_json(local/'frozen_protocol.json')
    dev=load_json(local/'predictions_development.json');ev=load_json(local/'predictions_evaluation.json')
    checks['selection_only_development']=all(p['session'] in c['calibration_sessions'] and p['registration']=='same_session' and p['split']=='development' for p in dev)
    expected_dev={(r['source_id'],r['registration'],v['name']) for r in d['rows'] if r['partition']=='calibration' and r['registration']=='same_session' for v in c['variants']}
    expected_ev={(r['source_id'],r['registration'],v) for r in d['rows'] if r['partition']=='evaluation' for v in selected['evaluate_variants']}
    for label,pp,expected in [('development',dev,expected_dev),('evaluation',ev,expected_ev)]:
        actual={(p['source_id'],p['registration'],p['method']) for p in pp}
        checks[label+'_coverage']=actual==expected and len(pp)==len(actual)
    dev_summary=read_csv(public/'development_summary.csv')
    for r in dev_summary:
        for k in ('cer','empty_ref_nonempty_output_rate'):r[k]=float(r[k]) if r[k] else None
        for k in ('deletions','short_deletions','low_energy_deletions'):r[k]=int(r[k])
    repeat=selected_candidates(dev_summary,c)
    checks['development_choice_recomputed']=all(selected[k]==repeat[k] for k in ('primary','efficacy_secondary','evaluate_variants','selection_trials'))
    parents={(p['source_id'],p['registration']):p for p in load_json(ROOT/base['results_dir']/'tasks.json') if p['method']=='wesep_verify'}
    features={(r['source_id'],r['registration']):r for r in d['rows']};variants={v['name']:v for v in c['variants']}
    safe=True;timebase=True;zeros=True;rules=True;key_prev=None;parent=None
    for p in ev:
        key=p['source_id'],p['registration']
        if key!=key_prev:parent,rate=sf.read(ROOT/parents[key]['audio'],dtype='float32');key_prev=key
        out,rate=sf.read(ROOT/p['audio'],dtype='float32')
        if rate!=16000 or len(out)!=len(parent):timebase=False;continue
        safe=safe and bool(np.all((out==parent)|(out==0)))
        zeros=zeros and ((not p['zero_guard']) or (not bool(np.any(out)) and p['prediction']==''))
        r=features[key]
        rules=rules and p['retained_intervals']==route_intervals(parents[key]['retained_intervals'],r['spans'],x[r['start']:r['end']],variants[p['method']],c)
    checks.update(parent_samples_or_zero=safe,timebase_preserved=timebase,zero_guard_correct=zeros,all_decisions_recomputed=rules)
    examples={e['id']:e for e in load_json(ROOT/base['data_dir']/'examples.json')}
    summary=read_csv(public/'summary.csv');counts_ok=True
    for method in selected['evaluate_variants']:
        for part in ('evaluation','internal_eval1','internal_eval2'):
            pp=[p for p in ev if p['method']==method and p['kind']=='conversation' and p['registration']=='same_session' and (part=='evaluation' or p['subset']==part)]
            m=metrics([score_row(p,p['prediction'],examples[p['source_id']]) for p in pp])
            r=next(r for r in summary if r['method']==method and r['partition']==part and r['kind']=='conversation' and r['registration']=='same_session')
            counts_ok=counts_ok and all(m[k]==int(r[k]) for k in ('reference_units','substitutions','deletions','insertions'))
    checks['public_counts_recomputed']=counts_ok
    audit=load_json(public/'baseline_reproduction.json')
    checks['original_rule_reproduced']=audit['interval_differences']==audit['transcript_differences']==0
    boot=load_json(public/'paired_bootstrap.json')
    checks['five_bootstrap_seeds']=set(r['bootstrap_seed'] for r in boot)==set(c['bootstrap_seeds'])
    timing=load_json(public/'end_to_end_timing.json')
    checks['soft_followup_validated']=load_json(public/'soft_followup/validation.json')['status']=='passed'
    checks['timing_methods']=set(r['method'] for r in timing['summary'])=={'wesep_verify_zero_guard'}|set(selected['evaluate_variants'])
    checks['timing_paired_workload']=all(len({r['source_id'] for r in timing['records'] if r['method']==m})==12 for m in {'wesep_verify_zero_guard'}|set(selected['evaluate_variants']))
    result={'status':'passed' if all(checks.values()) else 'failed','checks':checks,
        'development_trial_tasks':len(dev),'evaluation_tasks':len(ev),'development_predictions_sha256':file_hash(local/'predictions_development.json'),
        'selection_sha256':file_hash(local/'selected.json'),'evaluation_predictions_sha256':file_hash(local/'predictions_evaluation.json')}
    dump_json(public/'validation.json',result)
    sources=[CONFIG,'configs/target_speaker_stage4_soft.json','docs/STAGE4_PROTOCOL.md','docs/APPLIED_ACOUSTICS_CHECK.md','scripts/run_target_stage4.sh','tests/test_target_benchmark_stage4.py']
    sources += [p.relative_to(ROOT).as_posix() for p in (ROOT/'scripts/target_benchmark').glob('stage4*.py')]
    dump_json(public/'manifest.json',{'hash_algorithm':'SHA-256 after CRLF-to-LF text normalization',
        'sources':{p:normalized_text_hash(ROOT/p) for p in sources},
        'public_artifacts':{p.relative_to(ROOT).as_posix():normalized_text_hash(p) for p in sorted(public.rglob('*')) if p.is_file() and p.name!='manifest.json'}})
    print(result)
    if result['status']!='passed':raise SystemExit(1)

if __name__=='__main__':main()
