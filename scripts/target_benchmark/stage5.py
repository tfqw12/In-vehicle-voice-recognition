"""Local VAD-island identity rescue selected exclusively on calibration sessions."""
from __future__ import annotations
import argparse
from collections import defaultdict
import hashlib
import shutil
import time
import numpy as np
import soundfile as sf
from scripts.target_benchmark.protocol import load_json,dump_json,file_hash,fingerprint,mask_audio,merge_intervals
from scripts.target_benchmark.stage2 import ROOT,paths,infer,score_row
from scripts.target_benchmark.stage4 import inputs,provenance
from scripts.target_benchmark.analyze import metrics,utterance_features,write_csv
from scripts.target_benchmark.stage2_diagnostics import attribute_sdi

CONFIG='configs/target_speaker_stage5.json'


def feature_signature(c,base):
    return fingerprint({'source':file_hash(__file__),'config':c,
        'checkpoint':file_hash(ROOT/base['wesep_model']/'avg_model.pt'),
        'frontend':file_hash(ROOT/'scripts/target_benchmark/frontends.py')})


def split_islands(vad,maximum):
    if maximum<=0:raise ValueError('Maximum island length must be positive')
    out=[]
    for a,b in vad:
        if not 0<=a<b:raise ValueError('Invalid VAD interval')
        edges=np.linspace(a,b,max(1,int(np.ceil((b-a)/maximum)))+1)
        out.extend((float(lo),float(hi),float(b-a)) for lo,hi in zip(edges[:-1],edges[1:]))
    return out


def crop_span(a,b,duration,minimum):
    """Symmetric context for sub-400ms islands, shifted inward at audio boundaries."""
    if not 0<=a<b<=duration+1e-6:raise ValueError('Invalid crop interval')
    length=min(duration,max(b-a,minimum));lo=max(0,min((a+b-length)/2,duration-length))
    return lo,lo+length


def eligible_islands(islands,v,c):
    if v['scope']=='control':return []
    anchors=[s['dbfs'] for s in islands if s['extracted_cosine']>=.4 and s['raw_cosine']>=c['raw_min_cosine']]
    edge=float(np.median(anchors))-c['low_energy_drop_db'] if anchors else -np.inf
    out=[]
    for s in islands:
        identity=s['extracted_available'] and s['raw_available'] and s['extracted_cosine']>=v['threshold'] and s['raw_cosine']>=c['raw_min_cosine']
        short=s['island_seconds']<=c['short_island_seconds']
        weak=short or s['dbfs']<=edge
        if identity and (v['scope']=='all' or (v['scope']=='short' and short) or (v['scope']=='weak' and weak)):
            out.append([s['start'],s['end']])
    return merge_intervals(out)


def rescue_wave(parent,hard,extracted,islands,v,c,rate=16000):
    if parent.shape!=hard.shape or parent.shape!=extracted.shape:raise ValueError('Waveform shapes differ')
    if v['scope']=='control':raise ValueError('Control audio is provided by frozen experiment')
    source=parent if v['source']=='parent' else extracted
    restore=mask_audio(source,eligible_islands(islands,v,c),rate)
    out=hard.copy();replace=(hard==0)&(restore!=0);out[replace]=restore[replace]
    if not np.isfinite(out).all():raise ValueError('Nonfinite waveform')
    return out


def collect(c,phase):
    from scripts.target_benchmark.frontends import LocalFrontends
    import torch
    base,local,public,d,x=inputs(c);sig=feature_signature(c,base)
    tasks={(t['source_id'],t['registration']):t for t in load_json(ROOT/base['results_dir']/'tasks.json') if t['method']=='wesep_verify'}
    fdir=local/'island_features';fdir.mkdir(exist_ok=True)
    rows=[r for r in d['rows'] if (phase=='development' and r['partition']=='calibration' and r['registration']=='same_session') or (phase=='evaluation' and r['partition']=='evaluation')]
    frontend=None;started=time.perf_counter();fresh=0
    for i,r in enumerate(rows):
        t=tasks[r['source_id'],r['registration']];dest=fdir/(t['id']+'.json')
        ep=ROOT/base['results_dir']/'extracted'/f"{r['source_id']}_{r['registration']}.wav"
        rawpath=ROOT/base['data_dir']/'audio'/f"{r['source_id']}.wav"
        item_sig=fingerprint({'protocol':sig,'extracted':file_hash(ep),'raw':file_hash(rawpath),'enrollment':file_hash(ROOT/t['registration_audio'])})
        if dest.exists():
            if load_json(dest)['signature']!=item_sig:raise ValueError('Island feature provenance changed')
            continue
        if frontend is None:
            torch.cuda.reset_peak_memory_stats();frontend=LocalFrontends(base)
        ew,rate=sf.read(ep,dtype='float32');raw,rr=sf.read(rawpath,dtype='float32')
        if rate!=16000 or rr!=rate or raw.shape!=ew.shape:raise ValueError('Audio shape/rate mismatch')
        ef,_=frontend.features(ew);enroll=frontend.enrollment(ROOT/t['registration_audio']);islands=[]
        for a,b,whole in split_islands(ef['vad'],c['island_max_seconds']):
            lo,hi=crop_span(a,b,len(raw)/rate,c['minimum_embedding_seconds']);start,end=round(lo*rate),round(hi*rate)
            re=frontend.embedding(raw[start:end]);ee=frontend.embedding(ew[start:end])
            wave=ew[round(a*rate):round(b*rate)]
            islands.append(dict(start=a,end=b,island_seconds=whole,embedding_start=lo,embedding_end=hi,
                raw_cosine=float(re@enroll),extracted_cosine=float(ee@enroll),raw_available=bool(np.linalg.norm(re)>.1),
                extracted_available=bool(np.linalg.norm(ee)>.1),dbfs=float(10*np.log10(max(float(np.mean(wave.astype('float64')**2)),1e-12)))))
        dump_json(dest,dict(signature=item_sig,islands=islands));fresh+=1
        if i%20==0:print('ISLAND FEATURES',phase,i+1,'/',len(rows),'elapsed',round(time.perf_counter()-started,1),flush=True)
    resource={'phase':phase,'tasks':len(rows),'fresh_tasks':fresh,'wall_seconds':time.perf_counter()-started,'feature_signature':sig}
    if frontend is not None:
        resource.update(peak_allocated_mb=torch.cuda.max_memory_allocated()/2**20,peak_reserved_mb=torch.cuda.max_memory_reserved()/2**20,gpu=torch.cuda.get_device_name(0))
    dump_json(public/('features_'+phase+'.json'),resource)


def choose(rows,c):
    lookup={(r['method'],r['kind']):r for r in rows};b=lookup['hard_025','conversation'];old=lookup['cosine_original','conversation'];trials=[];s=c['selection']
    for v in c['variants']:
        n=v['name'];r=lookup[n,'conversation'];a=lookup[n,'target_absent']['empty_ref_nonempty_output_rate'];sil=lookup[n,'synthetic_silence']['empty_ref_nonempty_output_rate']
        checks=dict(total_d=r['deletions']<b['deletions'],short_d=r['short_deletions']<=b['short_deletions'],
            low_d=r['low_energy_deletions']<=b['low_energy_deletions'],stratum_improvement=r['short_deletions']<b['short_deletions'] or r['low_energy_deletions']<b['low_energy_deletions'],
            cer=r['cer']<=b['cer']+s['cer_allowance'],absent=a<=lookup['hard_025','target_absent']['empty_ref_nonempty_output_rate']+s['absent_allowance'],
            silence=sil<=lookup['hard_025','synthetic_silence']['empty_ref_nonempty_output_rate'])
        eligible=v['scope']!='control' and all(checks.values())
        trials.append(dict(method=n,eligible=eligible,checks=checks,objective=r['cer']+s['absent_weight']*a+s['silence_weight']*sil,
            preserves_original_deletions=r['deletions']<=old['deletions'] and r['short_deletions']<=old['short_deletions'] and r['low_energy_deletions']<=old['low_energy_deletions']))
    eligible=[r for r in trials if r['eligible']]
    winner=min(eligible,key=lambda r:(r['objective'],r['method']))['method'] if eligible else None
    return dict(rescue=winner,evaluate_variants=sorted(set(['cosine_original','hard_025']+([winner] if winner else []))),trials=trials)


def select(c):
    base,local,public,d,x=inputs(c);pp=load_json(local/'predictions_development.json')
    if any(p['split']!='development' or p['registration']!='same_session' or p['session'] not in c['calibration_sessions'] for p in pp):raise ValueError('Selection contains evaluation or fit data')
    ex={e['id']:e for e in load_json(ROOT/base['data_dir']/'examples.json')};c2=load_json(ROOT/c['stage2_config']);edge=load_json(ROOT/c2['public_dir']/'strata_protocol.json')['low_energy_dev_q25_relative_db']
    groups=defaultdict(list);ds=defaultdict(lambda:defaultdict(int));features={}
    for p in pp:
        n=p['method'];e=ex[p['source_id']];groups[n,p['kind']].append(score_row(p,p['prediction'],e))
        if p['kind']!='conversation':continue
        if p['source_id'] not in features:features[p['source_id']]=utterance_features(e)
        ff=features[p['source_id']]
        for f,a in zip(ff,attribute_sdi(e,p['prediction'],ff)):
            if f['duration']<=1:ds[n]['short_deletions']+=a['deletions']
            if f['relative_to_enrollment_db']<=edge:ds[n]['low_energy_deletions']+=a['deletions']
    rows=[dict(method=n,kind=k,**metrics(rr),short_deletions=ds[n]['short_deletions'],low_energy_deletions=ds[n]['low_energy_deletions']) for (n,k),rr in sorted(groups.items())]
    result=choose(rows,c);result.update(provenance=provenance(c,d),feature_signature=feature_signature(c,base),scope=c['scope'])
    dump_json(local/'selected.json',result);dump_json(public/'selected.json',result);write_csv(public/'development_summary.csv',rows)
    print('RESCUE SELECTED',result['rescue'],flush=True)


def run(c,phase):
    base,local,public,d,x=inputs(c);pv=provenance(c,d);own=feature_signature(c,base)
    frozen=dict(provenance=pv,feature_signature=own)
    if phase=='development':
        if (local/'frozen_protocol.json').exists() and load_json(local/'frozen_protocol.json')!=frozen:raise ValueError('Development source changed')
        dump_json(local/'frozen_protocol.json',frozen);dump_json(public/'protocol.json',dict(**frozen,config=c,
            selection_timing='Candidate family and criteria frozen before development ASR. Evaluation features computed only after selection.',
            output_policy='Keep hard-.25 samples unchanged. Restore selected exact parent or unverified-extraction samples at original gain. No output normalization.'))
        variants=c['variants']
    else:
        ss=load_json(local/'selected.json')
        if ss['provenance']!=pv or ss['feature_signature']!=own:raise ValueError('Frozen selection changed')
        variants=[v for v in c['variants'] if v['name'] in ss['evaluate_variants']]
        if ss['rescue'] is None:print('NO QUALIFYING RESCUE. Evaluation consists of cached controls only.',flush=True)
    needs_features=any(v['scope']!='control' for v in variants)
    if needs_features:collect(c,phase)
    controlc=load_json(ROOT/c['control_config']);_,cl,cp=paths(controlc)
    controls={(p['source_id'],p['registration'],p['method']):p for p in load_json(cl/('predictions_'+phase+'.json'))}
    parents={(p['source_id'],p['registration']):p for p in load_json(ROOT/base['results_dir']/'tasks.json') if p['method']=='wesep_verify'}
    audio=local/'audio';audio.mkdir(exist_ok=True);tasks=[]
    for r in d['rows']:
        if phase=='development' and (r['partition']!='calibration' or r['registration']!='same_session'):continue
        if phase=='evaluation' and r['partition']!='evaluation':continue
        key=r['source_id'],r['registration'];p=parents[key];hard=controls[*key,'cosine_025']
        parent,rate=sf.read(ROOT/p['audio'],dtype='float32');hw=sf.read(ROOT/hard['audio'],dtype='float32')[0]
        if needs_features:
            ew=sf.read(ROOT/base['results_dir']/'extracted'/f"{r['source_id']}_{r['registration']}.wav",dtype='float32')[0]
            islands=load_json(local/'island_features'/(p['id']+'.json'))['islands']
        for v in variants:
            if v['scope']=='control':
                old=controls[*key,'cosine_original' if v['name']=='cosine_original' else 'cosine_025'];out=sf.read(ROOT/old['audio'],dtype='float32')[0]
            else:out=rescue_wave(parent,hw,ew,islands,v,c,rate)
            dest=audio/(hashlib.sha256(out.astype('<f4').tobytes()).hexdigest()+'.wav')
            if not dest.exists():sf.write(dest,out,rate,subtype='FLOAT')
            t={k:r[k] for k in ('source_id','session','speaker','split','kind','registration','duration','subset')}
            t.update(id=r['source_id']+'__'+r['registration']+'__'+v['name'],method=v['name'],variant=v['name'],audio=dest.relative_to(ROOT).as_posix(),zero_guard=not bool(np.any(out)))
            tasks.append(t)
    dump_json(local/('tasks_'+phase+'.json'),tasks);dump_json(local/'tasks.json',[t for t in tasks if not t['zero_guard']])
    cache=local/'asr_cache';cache.mkdir(exist_ok=True)
    sources=[ROOT/load_json(ROOT/c['stage3_config'])['local_dir']/'asr_cache',ROOT/load_json(ROOT/c['stage3_config'])['local_dir']/'simple_control/asr_cache',cl/'asr_cache']
    softc=load_json(ROOT/'configs/target_speaker_stage4_soft.json');sources.append(ROOT/softc['local_dir']/'asr_cache')
    for source in sources:
        for path in sorted(source.glob('*.json')):
            if not (cache/path.name).exists():shutil.copy2(path,cache/path.name)
    infer(c);found={p['id']:p for p in load_json(local/'predictions.json')}
    results=[dict(t,prediction='',token_cap_hit=False) if t['zero_guard'] else found[t['id']] for t in tasks]
    dump_json(local/('predictions_'+phase+'.json'),results)
    if phase=='development':select(c)
    print('STAGE5',phase,'COMPLETE',len(results),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['development','evaluation']);a=p.parse_args();run(load_json(ROOT/CONFIG),a.phase)

if __name__=='__main__':main()
