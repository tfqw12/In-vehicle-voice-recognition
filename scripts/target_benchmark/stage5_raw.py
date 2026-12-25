"""Raw-mixture fallback for target speech omitted by extracted-audio VAD."""
from __future__ import annotations
import argparse
import hashlib
import shutil
import time
import numpy as np
import soundfile as sf
from scripts.target_benchmark.protocol import load_json,dump_json,file_hash,fingerprint,mask_audio,merge_intervals,intersection_seconds
from scripts.target_benchmark.stage2 import ROOT,paths,infer
from scripts.target_benchmark.stage4 import inputs,provenance
from scripts.target_benchmark.stage5 import split_islands,crop_span,feature_signature,select

CONFIG='configs/target_speaker_stage5_raw.json'


def raw_intervals(islands,v,c):
    out=[]
    for s in islands:
        if not s['raw_available'] or s['raw_cosine']<v['threshold']:continue
        if v['scope']=='short' and s['island_seconds']>c['short_island_seconds']:continue
        if v['missing_only'] and s['extracted_vad_fraction']>c['maximum_extracted_vad_fraction']:continue
        out.append([s['start'],s['end']])
    return merge_intervals(out)


def raw_wave(raw,hard,extracted,islands,v,c,rate=16000):
    if raw.shape!=hard.shape or raw.shape!=extracted.shape:raise ValueError('Waveform shapes differ')
    if not all(np.isfinite(w).all() for w in (raw,hard,extracted)):raise ValueError('Nonfinite waveform')
    peak=float(np.max(np.abs(raw),initial=0));target_peak=float(np.max(np.abs(extracted),initial=0))
    gain=(target_peak if target_peak>1e-7 else .9)/peak if peak>1e-7 else 0.
    source=raw*gain;restore=mask_audio(source,raw_intervals(islands,v,c),rate)
    out=hard.copy();take=(hard==0)&(restore!=0);out[take]=restore[take]
    return out,float(gain)


def config():
    c=load_json(ROOT/CONFIG);c['raw_source_sha256']=file_hash(__file__);return c


def collect(c,phase):
    from scripts.target_benchmark.frontends import LocalFrontends
    import torch
    base,local,public,d,x=inputs(c);sig=feature_signature(c,base)
    tasks={(p['source_id'],p['registration']):p for p in load_json(ROOT/base['results_dir']/'tasks.json') if p['method']=='wesep_verify'}
    fdir=local/'island_features';fdir.mkdir(exist_ok=True);frontend=None;started=time.perf_counter();fresh=0
    rows=[r for r in d['rows'] if (phase=='development' and r['partition']=='calibration' and r['registration']=='same_session') or (phase=='evaluation' and r['partition']=='evaluation')]
    for i,r in enumerate(rows):
        t=tasks[r['source_id'],r['registration']];dest=fdir/(t['id']+'.json')
        ep=ROOT/base['results_dir']/'extracted'/f"{r['source_id']}_{r['registration']}.wav"
        rp=ROOT/base['data_dir']/'audio'/f"{r['source_id']}.wav"
        item_sig=fingerprint(dict(protocol=sig,raw=file_hash(rp),extracted=file_hash(ep),enrollment=file_hash(ROOT/t['registration_audio'])))
        if dest.exists():
            if load_json(dest)['signature']!=item_sig:raise ValueError('Raw feature item changed')
            continue
        if frontend is None:torch.cuda.reset_peak_memory_stats();frontend=LocalFrontends(base)
        raw,rate=sf.read(rp,dtype='float32');ew,er=sf.read(ep,dtype='float32')
        if rate!=16000 or er!=rate or raw.shape!=ew.shape:raise ValueError('Audio shape/rate mismatch')
        rf,_=frontend.features(raw);ef,_=frontend.features(ew);enroll=frontend.enrollment(ROOT/t['registration_audio']);islands=[]
        for a,b,whole in split_islands(rf['vad'],c['island_max_seconds']):
            lo,hi=crop_span(a,b,len(raw)/rate,c['minimum_embedding_seconds']);re=frontend.embedding(raw[round(lo*rate):round(hi*rate)])
            islands.append(dict(start=a,end=b,island_seconds=whole,raw_cosine=float(re@enroll),raw_available=bool(np.linalg.norm(re)>.1),
                extracted_vad_fraction=intersection_seconds(ef['vad'],a,b)/(b-a)))
        dump_json(dest,dict(signature=item_sig,islands=islands));fresh+=1
        if i%40==0:print('RAW FEATURES',phase,i+1,'/',len(rows),'elapsed',round(time.perf_counter()-started,1),flush=True)
    res=dict(phase=phase,tasks=len(rows),fresh_tasks=fresh,wall_seconds=time.perf_counter()-started,feature_signature=sig)
    if frontend is not None:res.update(peak_allocated_mb=torch.cuda.max_memory_allocated()/2**20,peak_reserved_mb=torch.cuda.max_memory_reserved()/2**20,gpu=torch.cuda.get_device_name(0))
    dump_json(public/('features_'+phase+'.json'),res)


def run(c,phase):
    base,local,public,d,x=inputs(c);pv=provenance(c,d);fsig=feature_signature(c,base);frozen=dict(provenance=pv,feature_signature=fsig)
    if phase=='development':
        if (local/'frozen_protocol.json').exists() and load_json(local/'frozen_protocol.json')!=frozen:raise ValueError('Development source changed')
        dump_json(local/'frozen_protocol.json',frozen)
        dump_json(public/'protocol.json',dict(**frozen,config=c,
            history='Added after two development screens failed short/low-energy deletion criteria. Raw VAD replaces extracted VAD as rescue proposal source.',
            gain='Raw fallback globally peak-matched to unverified extraction. If extraction is zero, fallback peak is 0.9. Relative raw amplitude preserved. Hard-kept samples are immutable.',
            selection='Development only. Same deletion, CER, absent and silence constraints as prior two screens.'))
        variants=c['variants']
    else:
        ss=load_json(local/'selected.json')
        if ss['provenance']!=pv or ss['feature_signature']!=fsig:raise ValueError('Frozen selection changed')
        variants=[v for v in c['variants'] if v['name'] in ss['evaluate_variants']]
    need=any(v['scope']!='control' for v in variants)
    if need:collect(c,phase)
    cc=load_json(ROOT/c['control_config']);_,cl,cp=paths(cc)
    controls={(p['source_id'],p['registration'],p['method']):p for p in load_json(cl/('predictions_'+phase+'.json'))}
    parents={(p['source_id'],p['registration']):p for p in load_json(ROOT/base['results_dir']/'tasks.json') if p['method']=='wesep_verify'}
    audio=local/'audio';audio.mkdir(exist_ok=True);tasks=[]
    for r in d['rows']:
        if phase=='development' and (r['partition']!='calibration' or r['registration']!='same_session'):continue
        if phase=='evaluation' and r['partition']!='evaluation':continue
        key=r['source_id'],r['registration'];p=parents[key];hard=controls[*key,'cosine_025'];hw,rate=sf.read(ROOT/hard['audio'],dtype='float32')
        if need:
            raw=sf.read(ROOT/base['data_dir']/'audio'/f"{r['source_id']}.wav",dtype='float32')[0]
            ew=sf.read(ROOT/base['results_dir']/'extracted'/f"{r['source_id']}_{r['registration']}.wav",dtype='float32')[0]
            islands=load_json(local/'island_features'/(p['id']+'.json'))['islands']
        for v in variants:
            if v['scope']=='control':
                old=controls[*key,'cosine_original' if v['name']=='cosine_original' else 'cosine_025'];out=sf.read(ROOT/old['audio'],dtype='float32')[0];gain=0
            else:out,gain=raw_wave(raw,hw,ew,islands,v,c,rate)
            dest=audio/(hashlib.sha256(out.astype('<f4').tobytes()).hexdigest()+'.wav')
            if not dest.exists():sf.write(dest,out,rate,subtype='FLOAT')
            t={k:r[k] for k in ('source_id','session','speaker','split','kind','registration','duration','subset')}
            t.update(id=r['source_id']+'__'+r['registration']+'__'+v['name'],method=v['name'],variant=v['name'],audio=dest.relative_to(ROOT).as_posix(),zero_guard=not bool(np.any(out)),raw_fallback_gain=gain)
            tasks.append(t)
    dump_json(local/('tasks_'+phase+'.json'),tasks);dump_json(local/'tasks.json',[t for t in tasks if not t['zero_guard']])
    cache=local/'asr_cache';cache.mkdir(exist_ok=True);c3=load_json(ROOT/c['stage3_config'])
    sources=[ROOT/c3['local_dir']/'asr_cache',ROOT/c3['local_dir']/'simple_control/asr_cache',cl/'asr_cache']
    for cfg in ('configs/target_speaker_stage4_soft.json','configs/target_speaker_stage5.json','configs/target_speaker_stage5_bounded.json'):
        sources.append(ROOT/load_json(ROOT/cfg)['local_dir']/'asr_cache')
    for src in sources:
        for path in sorted(src.glob('*.json')):
            if not (cache/path.name).exists():shutil.copy2(path,cache/path.name)
    infer(c);found={p['id']:p for p in load_json(local/'predictions.json')}
    results=[dict(t,prediction='',token_cap_hit=False) if t['zero_guard'] else found[t['id']] for t in tasks]
    dump_json(local/('predictions_'+phase+'.json'),results)
    if phase=='development':select(c)
    print('STAGE5 RAW',phase,'COMPLETE',len(results),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['development','evaluation']);a=p.parse_args();run(config(),a.phase)

if __name__=='__main__':main()
