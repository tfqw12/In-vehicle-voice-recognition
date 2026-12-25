"""Development-adaptive bounded support repair using local VAD-island identity."""
from __future__ import annotations
import argparse
import hashlib
import shutil
import numpy as np
import soundfile as sf
from scripts.target_benchmark.protocol import load_json,dump_json,file_hash,mask_audio,merge_intervals,fingerprint
from scripts.target_benchmark.stage2 import ROOT,paths,infer
from scripts.target_benchmark.stage4 import inputs,provenance
from scripts.target_benchmark.stage5 import eligible_islands,collect,feature_signature,select

CONFIG='configs/target_speaker_stage5_bounded.json'


def intersect_intervals(a,b):
    return merge_intervals([(max(lo,x),min(hi,y)) for lo,hi in a for x,y in b if min(hi,y)>max(lo,x)])


def restore_intervals(islands,kept,v,c,duration):
    eligible=eligible_islands(islands,v,c);mode=v.get('limit','none');margin=v.get('limit_seconds',0)
    if margin<0:raise ValueError('Negative repair margin')
    if mode=='none':return eligible
    kept=merge_intervals(kept)
    if mode=='edge':
        allowed=merge_intervals([(max(0,a-margin),min(duration,b+margin)) for a,b in kept])
    elif mode=='gap':
        # Both edges must belong to the same identity-approved VAD island.
        allowed=[(b,x) for (a,b),(x,y) in zip(kept[:-1],kept[1:]) if 0<x-b<=margin+1e-9
            and any(lo<=b+1e-9 and hi>=x-1e-9 for lo,hi in eligible)]
    else:raise ValueError(mode)
    return intersect_intervals(eligible,allowed)


def bounded_wave(parent,hard,extracted,islands,kept,v,c,rate=16000):
    if parent.shape!=hard.shape or parent.shape!=extracted.shape:raise ValueError('Waveform shapes differ')
    source=parent if v['source']=='parent' else extracted
    intervals=restore_intervals(islands,kept,v,c,len(parent)/rate)
    restored=mask_audio(source,intervals,rate);out=hard.copy();take=(hard==0)&(restored!=0);out[take]=restored[take]
    if not np.isfinite(out).all():raise ValueError('Nonfinite waveform')
    return out


def config():
    c=load_json(ROOT/CONFIG)
    c['followup_source_sha256']=file_hash(__file__)
    return c


def run(c,phase):
    base,local,public,d,x=inputs(c);pv=provenance(c,d);own=feature_signature(c,base)
    origin=load_json(ROOT/c['feature_origin_config']);_,ol,op=paths(origin)
    frozen=dict(provenance=pv,feature_signature=own)
    if phase=='development':
        if (local/'frozen_protocol.json').exists() and load_json(local/'frozen_protocol.json')!=frozen:raise ValueError('Development source changed')
        origin_protocol=load_json(ol/'frozen_protocol.json')
        if origin_protocol['feature_signature']!=feature_signature(origin,base):raise ValueError('Origin feature source changed')
        dump_json(local/'frozen_protocol.json',frozen)
        dump_json(public/'protocol.json',dict(**frozen,config=c,
            feature_origin_protocol_sha256=file_hash(ol/'frozen_protocol.json'),
            history='Added after first development screen found only three new waveforms and no short/low-energy deletion benefit. No new internal evaluation results used.',
            selection='Same preregistered deletion/CER/absent constraints as initial local-island screen. Selection across a small, adaptive development candidate family.'))
        variants=c['variants']
    else:
        ss=load_json(local/'selected.json')
        if ss['provenance']!=pv or ss['feature_signature']!=own:raise ValueError('Frozen selection changed')
        variants=[v for v in c['variants'] if v['name'] in ss['evaluate_variants']]
    needs_features=any(v['scope']!='control' for v in variants)
    if phase=='evaluation' and needs_features:collect(c,phase)
    fdir=(ol if phase=='development' else local)/'island_features'
    cc=load_json(ROOT/c['control_config']);_,cl,cp=paths(cc)
    controls={(p['source_id'],p['registration'],p['method']):p for p in load_json(cl/('predictions_'+phase+'.json'))}
    parents={(p['source_id'],p['registration']):p for p in load_json(ROOT/base['results_dir']/'tasks.json') if p['method']=='wesep_verify'}
    audio=local/'audio';audio.mkdir(exist_ok=True);tasks=[]
    for r in d['rows']:
        if phase=='development' and (r['partition']!='calibration' or r['registration']!='same_session'):continue
        if phase=='evaluation' and r['partition']!='evaluation':continue
        key=r['source_id'],r['registration'];p=parents[key];hard=controls[*key,'cosine_025']
        parent,rate=sf.read(ROOT/p['audio'],dtype='float32');hw=sf.read(ROOT/hard['audio'],dtype='float32')[0]
        if needs_features:
            ep=ROOT/base['results_dir']/'extracted'/f"{r['source_id']}_{r['registration']}.wav"
            ew=sf.read(ep,dtype='float32')[0];feat=load_json(fdir/(p['id']+'.json'))
            # Verify each reused origin feature against exact audio and enrollment bytes.
            fsig=feature_signature(origin if phase=='development' else c,base)
            expected=fingerprint(dict(protocol=fsig,extracted=file_hash(ep),raw=file_hash(ROOT/base['data_dir']/'audio'/f"{r['source_id']}.wav"),enrollment=file_hash(ROOT/p['registration_audio'])))
            if feat['signature']!=expected:raise ValueError('Feature item provenance changed')
            islands=feat['islands']
        for v in variants:
            if v['scope']=='control':
                old=controls[*key,'cosine_original' if v['name']=='cosine_original' else 'cosine_025'];out=sf.read(ROOT/old['audio'],dtype='float32')[0]
            else:out=bounded_wave(parent,hw,ew,islands,hard['retained_intervals'],v,c,rate)
            dest=audio/(hashlib.sha256(out.astype('<f4').tobytes()).hexdigest()+'.wav')
            if not dest.exists():sf.write(dest,out,rate,subtype='FLOAT')
            t={k:r[k] for k in ('source_id','session','speaker','split','kind','registration','duration','subset')}
            t.update(id=r['source_id']+'__'+r['registration']+'__'+v['name'],method=v['name'],variant=v['name'],audio=dest.relative_to(ROOT).as_posix(),zero_guard=not bool(np.any(out)))
            tasks.append(t)
    dump_json(local/('tasks_'+phase+'.json'),tasks);dump_json(local/'tasks.json',[t for t in tasks if not t['zero_guard']])
    cache=local/'asr_cache';cache.mkdir(exist_ok=True)
    c3=load_json(ROOT/c['stage3_config']);cs=load_json(ROOT/'configs/target_speaker_stage4_soft.json')
    sources=[ROOT/c3['local_dir']/'asr_cache',ROOT/c3['local_dir']/'simple_control/asr_cache',cl/'asr_cache',ROOT/cs['local_dir']/'asr_cache',ol/'asr_cache']
    for src in sources:
        for path in sorted(src.glob('*.json')):
            if not (cache/path.name).exists():shutil.copy2(path,cache/path.name)
    infer(c);found={p['id']:p for p in load_json(local/'predictions.json')}
    results=[dict(t,prediction='',token_cap_hit=False) if t['zero_guard'] else found[t['id']] for t in tasks]
    dump_json(local/('predictions_'+phase+'.json'),results)
    if phase=='development':select(c)
    print('STAGE5 BOUNDED',phase,'COMPLETE',len(results),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['development','evaluation']);a=p.parse_args();run(config(),a.phase)

if __name__=='__main__':main()
