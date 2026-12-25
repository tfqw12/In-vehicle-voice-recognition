"""Recompute Stage-5 coverage, choices, waveforms, scores and release provenance."""
from __future__ import annotations
import csv
from pathlib import Path
import numpy as np
import soundfile as sf
from scripts.target_benchmark.protocol import ROOT,load_json,dump_json,file_hash
from scripts.target_benchmark.stage2 import paths,score_row
from scripts.target_benchmark.stage4 import inputs,provenance
from scripts.target_benchmark.stage5 import CONFIG,choose,rescue_wave,feature_signature
from scripts.target_benchmark.stage5_bounded import config as bounded_config,bounded_wave
from scripts.target_benchmark.stage5_raw import config as raw_config,raw_wave
from scripts.target_benchmark.stage5_low_vad import config as low_config,low_vad_wave,stricter_choice
from scripts.target_benchmark.analyze import metrics
from scripts.target_benchmark.stage3_validate import normalized_text_hash


def check_study(c,mode):
    base,local,public,d,x=inputs(c);ss=load_json(local/'selected.json');checks={}
    checks['selection_provenance']=ss['provenance']==provenance(c,d) and ss['feature_signature']==feature_signature(c,base)
    with (public/'development_summary.csv').open(encoding='utf8',newline='') as f:rows=list(csv.DictReader(f))
    for r in rows:
        for k in ('cer','empty_ref_nonempty_output_rate'):r[k]=float(r[k]) if r[k] else None
        for k in ('deletions','short_deletions','low_energy_deletions','short_sd','low_energy_sd','short_restored_samples','low_energy_restored_samples'):
            if k in r:r[k]=int(r[k])
    repeat=stricter_choice(rows,c) if mode=='low_vad' else choose(rows,c);checks['selection_recomputed']=all(repeat[k]==ss[k] for k in ('rescue','evaluate_variants','trials'))
    cc=load_json(ROOT/c['control_config']);_,cl,cp=paths(cc)
    parents={(p['source_id'],p['registration']):p for p in load_json(ROOT/base['results_dir']/'tasks.json') if p['method']=='wesep_verify'}
    variants={v['name']:v for v in c['variants']};examples={e['id']:e for e in load_json(ROOT/base['data_dir']/'examples.json')}
    with (public/'summary.csv').open(encoding='utf8',newline='') as f:summary=list(csv.DictReader(f))
    wave_ok=control_ok=zero_ok=scores_ok=hard_kept_ok=True;new_evaluation_tasks=0;counts={}
    for phase in ('development','evaluation'):
        pp=load_json(local/('predictions_'+phase+'.json'));counts[phase]=len(pp)
        expected_rows=[r for r in d['rows'] if (phase=='development' and r['partition']=='calibration' and r['registration']=='same_session') or (phase=='evaluation' and r['partition']=='evaluation')]
        names=list(variants) if phase=='development' else ss['evaluate_variants']
        expected={(r['source_id'],r['registration'],n) for r in expected_rows for n in names}
        actual={(p['source_id'],p['registration'],p['method']) for p in pp}
        checks[phase+'_coverage']=actual==expected and len(pp)==len(actual)
        controls={(p['source_id'],p['registration'],p['method']):p for p in load_json(cl/('predictions_'+phase+'.json'))}
        prev=None
        for p in pp:
            key=p['source_id'],p['registration'];v=variants[p['method']];out,rate=sf.read(ROOT/p['audio'],dtype='float32')
            if key!=prev:
                parent=sf.read(ROOT/parents[key]['audio'],dtype='float32')[0]
                hardp=controls[*key,'cosine_025'];hard=sf.read(ROOT/hardp['audio'],dtype='float32')[0]
                extracted=sf.read(ROOT/base['results_dir']/'extracted'/f"{p['source_id']}_{p['registration']}.wav",dtype='float32')[0]
                raw=sf.read(ROOT/base['data_dir']/'audio'/f"{p['source_id']}.wav",dtype='float32')[0]
                prev=key
            if v['scope']=='control':
                old=controls[*key,'cosine_original' if p['method']=='cosine_original' else 'cosine_025'];expected=sf.read(ROOT/old['audio'],dtype='float32')[0]
                control_ok=control_ok and p['prediction']==old['prediction'] and bool(np.array_equal(out,expected))
            else:
                origin=load_json(ROOT/c['feature_origin_config']) if mode=='bounded' and phase=='development' else c
                _,fl,_=paths(origin);islands=load_json(fl/'island_features'/(parents[key]['id']+'.json'))['islands']
                if mode=='low_vad':expected,gain=low_vad_wave(raw,hard,extracted,islands,v,c)
                elif mode=='raw':expected,gain=raw_wave(raw,hard,extracted,islands,v,c)
                elif mode=='bounded':expected=bounded_wave(parent,hard,extracted,islands,hardp['retained_intervals'],v,c)
                else:expected=rescue_wave(parent,hard,extracted,islands,v,c)
                hard_kept_ok=hard_kept_ok and bool(np.array_equal(out[hard!=0],hard[hard!=0]))
                if phase=='evaluation':new_evaluation_tasks+=1
            wave_ok=wave_ok and rate==16000 and bool(np.array_equal(out,expected))
            zero_ok=zero_ok and p['zero_guard']==(not bool(np.any(out))) and (not p['zero_guard'] or p['prediction']=='')
        for name in names:
            for kind in ('conversation','target_absent','synthetic_silence'):
                rr=[score_row(p,p['prediction'],examples[p['source_id']]) for p in pp if p['method']==name and p['kind']==kind and p['registration']=='same_session']
                m=metrics(rr);stored=next(r for r in summary if r['partition']==phase and r['method']==name and r['kind']==kind and r['registration']=='same_session')
                scores_ok=scores_ok and all(m[k]==int(stored[k]) for k in ('reference_units','substitutions','deletions','insertions'))
    checks.update(all_waveforms_recomputed=wave_ok,controls_exactly_reproduced=control_ok,zero_guard_valid=zero_ok,hard_kept_samples_immutable=hard_kept_ok,public_counts_recomputed=scores_ok,
        novel_evaluation_matches_selection=(new_evaluation_tasks==456 if ss['rescue'] else new_evaluation_tasks==0))
    if ss['rescue']:
        boot=load_json(public/'paired_bootstrap.json');db=load_json(public/'deletion_bootstrap.json');sdb=load_json(public/'stratum_s_plus_d_bootstrap.json')
        checks['five_bootstrap_seeds']=set(r['seed'] for r in boot)==set(c['bootstrap_seeds']) and len(boot)==10 and len(db)==40 and len(sdb)==40
        if (public/'end_to_end_timing.json').exists():
            timing=load_json(public/'end_to_end_timing.json');checks['paired_timing']=set(r['method'] for r in timing['summary'])==set(ss['evaluate_variants']) and all(r['n']==12 for r in timing['summary']) and all(len({r['source_id'] for r in timing['records'] if r['method']==n})==12 for n in ss['evaluate_variants'])
            checks['timing_within_local_memory']=all(r['peak_reserved_mb']<=8192 for r in timing['summary'])
        else:checks['paired_timing']=False
    if mode=='low_vad':checks['development_waveform_recovery_and_sd_checks']=all(('actual_recovery' in r['checks'] and 'sd_improvement' in r['checks']) for r in ss['trials'])
    result=dict(status='passed' if all(checks.values()) else 'failed',checks=checks,task_counts=counts,new_evaluation_tasks=new_evaluation_tasks,
        development_predictions_sha256=file_hash(local/'predictions_development.json'),evaluation_predictions_sha256=file_hash(local/'predictions_evaluation.json'),selection_sha256=file_hash(local/'selected.json'))
    dump_json(public/'validation.json',result);print(c['version'],result['status'],checks,flush=True)
    return result


def main():
    configs=[(load_json(ROOT/CONFIG),'initial'),(bounded_config(),'bounded'),(raw_config(),'raw'),(low_config(),'low_vad')]
    results=[check_study(c,mode) for c,mode in configs];public=ROOT/configs[0][0]['public_dir']
    sources=['configs/target_speaker_stage5.json','configs/target_speaker_stage5_bounded.json','configs/target_speaker_stage5_raw.json','configs/target_speaker_stage5_low_vad.json','docs/STAGE5_PROTOCOL.md','docs/STAGE5_DECISION.md','docs/JOURNAL_AUTHOR_GUIDES.md','README.md','docs/REPRODUCIBILITY.md','.gitattributes','.gitignore','scripts/target_benchmark/release.py','scripts/run_target_stage5.sh','tests/test_target_benchmark_stage5.py']
    sources += [p.relative_to(ROOT).as_posix() for p in (ROOT/'scripts/target_benchmark').glob('stage5*.py')]
    dump_json(public/'manifest.json',dict(hash_algorithm='SHA-256 after CRLF-to-LF text normalization',sources={p:normalized_text_hash(ROOT/p) for p in sources},public_artifacts={p.relative_to(ROOT).as_posix():normalized_text_hash(p) for p in sorted(public.rglob('*')) if p.is_file() and p.name!='manifest.json'}))
    if any(r['status']!='passed' for r in results):raise SystemExit(1)

if __name__=='__main__':main()
