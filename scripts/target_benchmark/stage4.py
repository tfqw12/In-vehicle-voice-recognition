"""Development-selected deterministic protection for sustained-cosine routing."""
from __future__ import annotations
import argparse
from collections import defaultdict
import hashlib
from pathlib import Path
import shutil
import numpy as np
import soundfile as sf
from scripts.target_benchmark.protocol import (load_json,dump_json,file_hash,fingerprint,
    mask_audio,merge_intervals,intersection_seconds)
from scripts.target_benchmark.stage2 import ROOT,paths,read_dataset,score_row,infer
from scripts.target_benchmark.stage3 import conservative_intervals
from scripts.target_benchmark.stage1_analysis import interval_subtract
from scripts.target_benchmark.analyze import metrics,write_csv,utterance_features
from scripts.target_benchmark.stage2_diagnostics import attribute_sdi

CONFIG='configs/target_speaker_stage4.json'


def inputs(c):
    base,local,public=paths(c)
    c2=load_json(ROOT/c['stage2_config']);d,x,y,occ=read_dataset(ROOT/c2['local_dir'])
    return base,local,public,d,x


def intersects(intervals,a,b):
    return intersection_seconds(intervals,a,b)>1e-9


def protected_intervals(spans,x,v,c):
    """Use waveform-derived features alone. Return parent-preserving exemptions."""
    spans=np.asarray(spans,float);x=np.asarray(x,float)
    if spans.shape!=(len(x),2) or x.shape[1]!=12:raise ValueError('Invalid feature shape')
    if not np.isfinite(x).all():raise ValueError('Nonfinite observable feature')
    mode=v['protection']
    if mode=='none':return []
    anchor=((x[:,0]>=c['anchor_cosine'])&(x[:,9]>.5))|((x[:,1]>=c['anchor_cosine'])&(x[:,10]>.5))
    anchors=[list(s) for s,on in zip(spans,anchor) if on]
    if not anchors:return []
    duration=spans[-1,1] if len(spans) else 0
    radius=v.get('expansion_seconds',c['nearby_anchor_seconds'])
    around=merge_intervals([(max(0,a-radius),min(duration,b+radius)) for a,b in anchors])
    if mode=='anchor':return around
    active=x[:,4]>=c['active_fraction']
    islands=merge_intervals([list(s) for s,on in zip(spans,active) if on])
    keep=[]
    if mode in ('short','short_energy'):
        for a,b in islands:
            if b-a<=c['maximum_island_seconds'] and intersects(around,a,b):keep.append((a,b))
    if mode in ('low_energy','short_energy'):
        anchor_energy=x[anchor&(x[:,10]>.5),6]
        if len(anchor_energy):
            edge=float(np.median(anchor_energy))-c['low_energy_drop_db']
            for (a,b),on,energy in zip(spans,active,x[:,6]):
                if on and energy<=edge and intersects(around,a,b):keep.append((a,b))
    if mode not in ('short','low_energy','short_energy'):raise ValueError(mode)
    return merge_intervals(keep)


def route_intervals(parent,spans,x,v,c):
    cc={'segment_max_cosine':v['cosine_bound'],'minimum_negative_run_seconds':v['minimum_run_seconds'],
        'protected_margin_seconds':v['margin_seconds']}
    routed=conservative_intervals(parent,spans,np.zeros(len(x)),x,.3,cc)
    removed=interval_subtract(parent,routed)
    protect=protected_intervals(spans,x,v,c)
    suppressed=interval_subtract(removed,protect)
    return interval_subtract(parent,suppressed)


def provenance(c,d):
    base=load_json(ROOT/c['base_config']);c2=load_json(ROOT/c['stage2_config'])
    return {'config_sha256':fingerprint(c),'dataset_signature':d['signature'],
        'frames_sha256':file_hash(ROOT/c2['local_dir']/'frames.npz'),
        'source_sha256':file_hash(__file__),
        'routing_dependencies_sha256':{n:file_hash(ROOT/'scripts/target_benchmark'/n) for n in ('stage3.py','stage1_analysis.py','protocol.py')},
        'parent_tasks_sha256':file_hash(ROOT/base['results_dir']/'tasks.json'),
        'parent_thresholds_sha256':file_hash(ROOT/base['results_dir']/'thresholds.json')}


def shared_cache(c,local,public,phase):
    """Earlier frozen experiments win before this study has any cached output."""
    c3=load_json(ROOT/c['stage3_config']);dest=local/'asr_cache';dest.mkdir(exist_ok=True)
    sources=[ROOT/c3['local_dir']/'asr_cache',ROOT/c3['local_dir']/'simple_control/asr_cache']
    copied=0;conflicts=0
    for source in sources:
        for p in sorted(source.glob('*.json')):
            q=dest/p.name
            if q.exists():
                conflicts+=int(load_json(q)['result']['text']!=load_json(p)['result']['text'])
            else:shutil.copy2(p,q);copied+=1
    dump_json(public/('shared_cache_'+phase+'.json'),{'copied':copied,'existing_text_differences':conflicts,
        'policy':'Existing outputs are immutable. Earlier Stage-3 results have precedence when initializing this study. Exact-waveform keys and model compatibility checks control reuse.'})


def run(c,phase):
    base,local,public,d,x=inputs(c);pv=provenance(c,d)
    if phase=='development':
        if (local/'frozen_protocol.json').exists() and load_json(local/'frozen_protocol.json')!=pv:
            raise ValueError('Existing development provenance changed')
        dump_json(local/'frozen_protocol.json',pv)
        dump_json(public/'protocol.json',dict(pv,config=c,selection_data='Calibration sessions and same-session registration only',
            timing='Offline 2-second speaker embedding contexts. Central gates are 0.5 seconds.',
            restoration='Protection restores only parent verified samples. Parent-zero speech remains an upstream failure.',
            labels='Router uses waveform features only. References and nearfield recordings are offline scoring data.'))
        variants=c['variants']
    elif phase=='evaluation':
        selected=load_json(local/'selected.json')
        if selected['provenance']!=pv:raise ValueError('Frozen selection provenance changed')
        names=set(selected['evaluate_variants'])
        variants=[v for v in c['variants'] if v['name'] in names]
    else:raise ValueError(phase)
    parents={(p['source_id'],p['registration']):p for p in load_json(ROOT/base['results_dir']/'tasks.json') if p['method']=='wesep_verify'}
    audio=local/'audio';audio.mkdir(exist_ok=True);tasks=[]
    for r in d['rows']:
        if phase=='development' and (r['partition']!='calibration' or r['registration']!='same_session'):continue
        if phase=='evaluation' and r['partition']!='evaluation':continue
        if phase=='development' and r['session'] not in c['calibration_sessions']:raise ValueError('Unexpected session')
        p=parents[r['source_id'],r['registration']];wave,rate=sf.read(ROOT/p['audio'],dtype='float32')
        for v in variants:
            keep=route_intervals(p['retained_intervals'],r['spans'],x[r['start']:r['end']],v,c)
            out=mask_audio(wave,keep);zero=not bool(np.any(out));same=bool(np.array_equal(out,wave))
            path=ROOT/p['audio'] if same else audio/(hashlib.sha256(out.astype('<f4').tobytes()).hexdigest()+'.wav')
            if not path.exists():sf.write(path,out,rate,subtype='FLOAT')
            t={k:r[k] for k in ('source_id','session','speaker','split','kind','registration','duration','subset')}
            t.update(id=r['source_id']+'__'+r['registration']+'__'+v['name'],method=v['name'],variant=v['name'],
                audio=path.relative_to(ROOT).as_posix(),retained_intervals=keep,zero_guard=zero,unchanged=same)
            tasks.append(t)
    dump_json(local/('tasks_'+phase+'.json'),tasks)
    dump_json(local/'tasks.json',[t for t in tasks if not t['zero_guard']])
    shared_cache(c,local,public,phase);infer(c)
    pred={p['id']:p for p in load_json(local/'predictions.json')}
    results=[dict(t,prediction='',token_cap_hit=False) if t['zero_guard'] else pred[t['id']] for t in tasks]
    dump_json(local/('predictions_'+phase+'.json'),results)
    print('STAGE4',phase,'COMPLETE',len(results),flush=True)


def selected_candidates(summaries,c):
    """Select on development ASR only, retaining original as explicit fallback."""
    lookup={(r['method'],r['kind']):r for r in summaries}
    names=[v['name'] for v in c['variants']];s=c['selection'];original=lookup['cosine_original','conversation']
    absent0=lookup['cosine_original','target_absent']['empty_ref_nonempty_output_rate'];candidates=[]
    for name in names:
        r=lookup[name,'conversation'];a=lookup[name,'target_absent']['empty_ref_nonempty_output_rate'];sil=lookup[name,'synthetic_silence']['empty_ref_nonempty_output_rate']
        objective=r['cer']+s['absent_weight']*a+s['silence_weight']*sil
        eligible=(r['cer']<=original['cer']+s['cer_allowance'] and r['deletions']<=original['deletions']
            and a<=absent0+s['absent_allowance'] and r['short_deletions']<=original['short_deletions']
            and r['low_energy_deletions']<=original['low_energy_deletions'])
        candidates.append({'method':name,'objective':objective,'protection_eligible':eligible})
    order=lambda r:(r['objective'],names.index(r['method']))
    efficacy=min(candidates,key=order)['method']
    balanced=min([r for r in candidates if r['protection_eligible']],key=order)['method']
    return {'primary':balanced,'efficacy_secondary':efficacy,
        'evaluate_variants':sorted(set(('cosine_original',balanced,efficacy))),'selection_trials':candidates}


def select(c):
    base,local,public,d,x=inputs(c);pv=provenance(c,d)
    if load_json(local/'frozen_protocol.json')!=pv:raise ValueError('Development source or input changed')
    pp=load_json(local/'predictions_development.json')
    if any(p['split']!='development' or p['registration']!='same_session' or p['session'] not in c['calibration_sessions'] for p in pp):
        raise ValueError('Selection includes noncalibration data')
    examples={e['id']:e for e in load_json(ROOT/base['data_dir']/'examples.json')}
    c2=load_json(ROOT/c['stage2_config']);edge=load_json(ROOT/c2['public_dir']/'strata_protocol.json')['low_energy_dev_q25_relative_db']
    groups=defaultdict(list);dels=defaultdict(lambda:defaultdict(int));features={}
    for p in pp:
        groups[p['method'],p['kind']].append(score_row(p,p['prediction'],examples[p['source_id']]))
        if p['kind']!='conversation':continue
        e=examples[p['source_id']]
        if p['source_id'] not in features:features[p['source_id']]=utterance_features(e)
        ff=features[p['source_id']];aa=attribute_sdi(e,p['prediction'],ff)
        for f,a in zip(ff,aa):
            if f['duration']<=1:dels[p['method']]['short_deletions']+=a['deletions']
            if f['relative_to_enrollment_db']<=edge:dels[p['method']]['low_energy_deletions']+=a['deletions']
    rows=[{'method':name,'kind':kind,**metrics(rr),**dels[name]} for (name,kind),rr in sorted(groups.items())]
    selected=selected_candidates(rows,c);selected.update(provenance=pv,scope=c['scope'])
    dump_json(local/'selected.json',selected);dump_json(public/'selected.json',selected)
    write_csv(public/'development_summary.csv',rows)
    print('SELECTED',selected['primary'],selected['efficacy_secondary'],flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['development','select','evaluation']);args=parser.parse_args()
    c=load_json(ROOT/CONFIG)
    if args.action=='select':select(c)
    else:run(c,args.action)

if __name__=='__main__':main()
