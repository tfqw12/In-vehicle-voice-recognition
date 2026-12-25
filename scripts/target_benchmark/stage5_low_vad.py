"""Low-threshold raw VAD fallback with stricter short/low-energy development checks."""
from __future__ import annotations
import argparse
from collections import defaultdict
import hashlib
import shutil
import time
import numpy as np
import soundfile as sf
from scripts.target_benchmark.protocol import ROOT,load_json,dump_json,file_hash,fingerprint
from scripts.target_benchmark.stage2 import paths,infer,score_row
from scripts.target_benchmark.stage4 import inputs,provenance
from scripts.target_benchmark.stage5 import split_islands,crop_span,feature_signature,choose
from scripts.target_benchmark.stage5_raw import raw_wave
from scripts.target_benchmark.analyze import metrics,utterance_features,write_csv
from scripts.target_benchmark.stage2_diagnostics import attribute_sdi

CONFIG='configs/target_speaker_stage5_low_vad.json'


def config():
    c=load_json(ROOT/CONFIG);c['low_vad_source_sha256']=file_hash(__file__);c['raw_router_sha256']=file_hash(ROOT/'scripts/target_benchmark/stage5_raw.py');return c


def low_vad_wave(raw,hard,extracted,islands,v,c,rate=16000):
    selected=[s for s in islands if abs(s['vad_threshold']-v['vad_threshold'])<1e-8]
    return raw_wave(raw,hard,extracted,selected,v,c,rate)


def collect(c,phase):
    import torch
    from silero_vad import get_speech_timestamps
    from scripts.target_benchmark.frontends import LocalFrontends
    base,local,public,d,x=inputs(c);sig=feature_signature(c,base)
    parents={(p['source_id'],p['registration']):p for p in load_json(ROOT/base['results_dir']/'tasks.json') if p['method']=='wesep_verify'}
    fdir=local/'island_features';fdir.mkdir(exist_ok=True);frontend=None;start=time.perf_counter();fresh=0
    for i,r in enumerate(d['rows']):
        if phase=='development' and (r['partition']!='calibration' or r['registration']!='same_session'):continue
        if phase=='evaluation' and r['partition']!='evaluation':continue
        p=parents[r['source_id'],r['registration']];rp=ROOT/base['data_dir']/'audio'/f"{r['source_id']}.wav"
        ep=ROOT/base['results_dir']/'extracted'/f"{r['source_id']}_{r['registration']}.wav";dest=fdir/(p['id']+'.json')
        item_sig=fingerprint(dict(protocol=sig,raw=file_hash(rp),extracted=file_hash(ep),enrollment=file_hash(ROOT/p['registration_audio'])))
        if dest.exists():
            if load_json(dest)['signature']!=item_sig:raise ValueError('Low-VAD feature provenance changed')
            continue
        if frontend is None:torch.cuda.reset_peak_memory_stats();frontend=LocalFrontends(base)
        raw,rate=sf.read(rp,dtype='float32');enroll=frontend.enrollment(ROOT/p['registration_audio']);islands=[]
        if rate!=16000:raise ValueError('Invalid sample rate')
        for threshold in c['vad_thresholds']:
            vad=get_speech_timestamps(torch.from_numpy(raw.copy()),frontend.extractor.vad,sampling_rate=rate,threshold=threshold,
                min_speech_duration_ms=c['min_speech_duration_ms'],min_silence_duration_ms=c['min_silence_duration_ms'],speech_pad_ms=c['speech_pad_ms'])
            intervals=[[s['start']/rate,s['end']/rate] for s in vad]
            for a,b,whole in split_islands(intervals,c['island_max_seconds']):
                lo,hi=crop_span(a,b,len(raw)/rate,c['minimum_embedding_seconds']);re=frontend.embedding(raw[round(lo*rate):round(hi*rate)])
                islands.append(dict(start=a,end=b,island_seconds=whole,raw_cosine=float(re@enroll),raw_available=bool(np.linalg.norm(re)>.1),
                    extracted_vad_fraction=0.,vad_threshold=threshold))
        dump_json(dest,dict(signature=item_sig,islands=islands));fresh+=1
    resource=dict(phase=phase,fresh_tasks=fresh,wall_seconds=time.perf_counter()-start,feature_signature=sig)
    if frontend is not None:resource.update(peak_allocated_mb=torch.cuda.max_memory_allocated()/2**20,peak_reserved_mb=torch.cuda.max_memory_reserved()/2**20,gpu=torch.cuda.get_device_name(0))
    dump_json(public/('features_'+phase+'.json'),resource);print('LOW VAD FEATURES',phase,fresh,flush=True)


def stricter_choice(rows,c):
    result=choose(rows,c);lookup={(r['method'],r['kind']):r for r in rows};b=lookup['hard_025','conversation']
    for trial in result['trials']:
        r=lookup[trial['method'],'conversation'];extra=dict(short_sd=r['short_sd']<=b['short_sd'],low_sd=r['low_energy_sd']<=b['low_energy_sd'],
            sd_improvement=r['short_sd']<b['short_sd'] or r['low_energy_sd']<b['low_energy_sd'],
            actual_recovery=r['short_restored_samples']>0 or r['low_energy_restored_samples']>0)
        trial['checks'].update(extra);trial['eligible']=trial['eligible'] and all(extra.values())
    eligible=[r for r in result['trials'] if r['eligible']];winner=min(eligible,key=lambda r:(r['objective'],r['method']))['method'] if eligible else None
    result.update(rescue=winner,evaluate_variants=sorted(set(['cosine_original','hard_025']+([winner] if winner else []))))
    return result


def select(c):
    base,local,public,d,x=inputs(c);pp=load_json(local/'predictions_development.json')
    if any(p['split']!='development' or p['registration']!='same_session' or p['session'] not in c['calibration_sessions'] for p in pp):raise ValueError('Selection includes evaluation/fit data')
    examples={e['id']:e for e in load_json(ROOT/base['data_dir']/'examples.json')}
    edge=load_json(ROOT/load_json(ROOT/c['stage2_config'])['public_dir']/'strata_protocol.json')['low_energy_dev_q25_relative_db']
    hard={(p['source_id'],p['registration']):p for p in pp if p['method']=='hard_025'}
    groups=defaultdict(list);counts=defaultdict(lambda:defaultdict(int));features={}
    for p in pp:
        name=p['method'];e=examples[p['source_id']];groups[name,p['kind']].append(score_row(p,p['prediction'],e))
        if p['kind']!='conversation':continue
        if e['id'] not in features:features[e['id']]=utterance_features(e)
        ff=features[e['id']];aa=attribute_sdi(e,p['prediction'],ff)
        out=sf.read(ROOT/p['audio'],dtype='float32')[0];hw=sf.read(ROOT/hard[e['id'],'same_session']['audio'],dtype='float32')[0]
        for f,a in zip(ff,aa):
            labels=(['short'] if f['duration']<=1 else [])+(['low_energy'] if f['relative_to_enrollment_db']<=edge else [])
            lo,hi=round(f['start']*16000),round(f['end']*16000)
            for label in labels:
                counts[name][label+'_deletions']+=a['deletions'];counts[name][label+'_sd']+=a['deletions']+a['substitutions']
                counts[name][label+'_restored_samples']+=int(np.sum((hw[lo:hi]==0)&(out[lo:hi]!=0)))
    rows=[dict(method=n,kind=k,**metrics(rr),**{key:counts[n][key] for key in ('short_deletions','low_energy_deletions','short_sd','low_energy_sd','short_restored_samples','low_energy_restored_samples')}) for (n,k),rr in sorted(groups.items())]
    result=stricter_choice(rows,c);winner=result['rescue']
    result.update(provenance=provenance(c,d),feature_signature=feature_signature(c,base),scope=c['scope'])
    write_csv(public/'development_summary.csv',rows);dump_json(local/'selected.json',result);dump_json(public/'selected.json',result)
    print('LOW VAD SELECTED',winner,flush=True)


def run(c,phase):
    base,local,public,d,x=inputs(c);pv=provenance(c,d);fsig=feature_signature(c,base);frozen=dict(provenance=pv,feature_signature=fsig)
    if phase=='development':
        if (local/'frozen_protocol.json').exists() and load_json(local/'frozen_protocol.json')!=frozen:raise ValueError('Low-VAD source changed')
        dump_json(local/'frozen_protocol.json',frozen);dump_json(public/'protocol.json',dict(**frozen,config=c,
            history='Proposed from development layer audit while earlier raw fallback internal inference was pending. Stratum S+D and actual restored target-interval samples added before any low-VAD ASR.',
            gain='Raw peak-matched fallback. Existing hard-kept samples immutable. VAD thresholds .25/.15 and 80ms speech minimum jointly vary from the default proposal settings.'))
        variants=c['variants']
    else:
        ss=load_json(local/'selected.json')
        if ss['provenance']!=pv or ss['feature_signature']!=fsig:raise ValueError('Frozen selection changed')
        variants=[v for v in c['variants'] if v['name'] in ss['evaluate_variants']]
    need=any(v['scope']!='control' for v in variants)
    if need:collect(c,phase)
    cc=load_json(ROOT/c['control_config']);_,cl,_=paths(cc)
    controls={(p['source_id'],p['registration'],p['method']):p for p in load_json(cl/('predictions_'+phase+'.json'))}
    parents={(p['source_id'],p['registration']):p for p in load_json(ROOT/base['results_dir']/'tasks.json') if p['method']=='wesep_verify'}
    audio=local/'audio';audio.mkdir(exist_ok=True);tasks=[]
    for r in d['rows']:
        if phase=='development' and (r['partition']!='calibration' or r['registration']!='same_session'):continue
        if phase=='evaluation' and r['partition']!='evaluation':continue
        key=r['source_id'],r['registration'];hard=controls[*key,'cosine_025'];hw,rate=sf.read(ROOT/hard['audio'],dtype='float32')
        if need:
            raw=sf.read(ROOT/base['data_dir']/'audio'/f"{r['source_id']}.wav",dtype='float32')[0];ew=sf.read(ROOT/base['results_dir']/'extracted'/f"{r['source_id']}_{r['registration']}.wav",dtype='float32')[0]
            islands=load_json(local/'island_features'/(parents[key]['id']+'.json'))['islands']
        for v in variants:
            if v['scope']=='control':out=sf.read(ROOT/controls[*key,'cosine_original' if v['name']=='cosine_original' else 'cosine_025']['audio'],dtype='float32')[0];gain=0
            else:out,gain=low_vad_wave(raw,hw,ew,islands,v,c,rate)
            dest=audio/(hashlib.sha256(out.astype('<f4').tobytes()).hexdigest()+'.wav')
            if not dest.exists():sf.write(dest,out,rate,subtype='FLOAT')
            t={k:r[k] for k in ('source_id','session','speaker','split','kind','registration','duration','subset')}
            t.update(id=r['source_id']+'__'+r['registration']+'__'+v['name'],method=v['name'],variant=v['name'],audio=dest.relative_to(ROOT).as_posix(),zero_guard=not bool(np.any(out)),raw_fallback_gain=gain)
            tasks.append(t)
    dump_json(local/('tasks_'+phase+'.json'),tasks);dump_json(local/'tasks.json',[t for t in tasks if not t['zero_guard']])
    cache=local/'asr_cache';cache.mkdir(exist_ok=True);c3=load_json(ROOT/c['stage3_config'])
    sources=[ROOT/c3['local_dir']/'asr_cache',ROOT/c3['local_dir']/'simple_control/asr_cache',cl/'asr_cache']
    for cfg in ('configs/target_speaker_stage4_soft.json','configs/target_speaker_stage5.json','configs/target_speaker_stage5_bounded.json','configs/target_speaker_stage5_raw.json'):sources.append(ROOT/load_json(ROOT/cfg)['local_dir']/'asr_cache')
    for source in sources:
        for path in sorted(source.glob('*.json')):
            if not (cache/path.name).exists():shutil.copy2(path,cache/path.name)
    infer(c);found={p['id']:p for p in load_json(local/'predictions.json')};results=[dict(t,prediction='',token_cap_hit=False) if t['zero_guard'] else found[t['id']] for t in tasks]
    dump_json(local/('predictions_'+phase+'.json'),results)
    if phase=='development':select(c)
    print('STAGE5 LOW VAD',phase,'COMPLETE',len(results),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['development','evaluation']);a=p.parse_args();run(config(),a.phase)

if __name__=='__main__':main()
