"""Fresh-feature batch-one runtime for three frozen conservative routers."""
import argparse
from collections import defaultdict
from pathlib import Path
import time
import numpy as np
import soundfile as sf
from scripts.target_benchmark.protocol import load_json,dump_json,mask_audio,file_hash
from scripts.target_benchmark.stage2 import ROOT,paths,frame_features,aggregate_features
from scripts.target_benchmark.stage3 import p1,conservative_intervals,inputs,check_frozen
from scripts.target_benchmark.frontends import LocalFrontends,gate_intervals,score_features
from scripts.target_benchmark.analyze import write_csv


def runtime_route(frontend,wave,enrollment,models,selected,seed,c,verify_threshold):
    extracted=frontend.extract(wave,enrollment)[0]
    ef,_=frontend.features(extracted,use_cache=False,representation='frame')
    emb=frontend.enrollment(enrollment)
    kept=gate_intervals(ef,score_features(ef,emb,'frame'),verify_threshold,'frame')
    verified=mask_audio(extracted,kept)
    if seed is None:return verified,not bool(np.any(verified))
    rf,_=frontend.features(wave,use_cache=False,representation='frame')
    x,spans=frame_features(rf,ef,emb,wave,extracted,sf.info(enrollment).duration)
    m=models[str(seed)];fp=p1(m['activity'],x)
    wp=p1(m['window'],aggregate_features(x,fp,spans).reshape(1,-1))[0]
    policy=selected['seeds'][str(seed)]['policy']
    if wp<policy['window_cut']:return np.zeros_like(verified),True
    kept=conservative_intervals(kept,spans,fp,x,policy['segment_cut'],c)
    result=mask_audio(verified,kept)
    return result,not bool(np.any(result))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config',type=Path,default=ROOT/'configs/target_speaker_stage3.json')
    ap.add_argument('--items',type=int,default=12);args=ap.parse_args()
    c=load_json(args.config);base,local,public,d,x,y=inputs(c);check_frozen(c,local,d)
    import joblib
    import torch
    from deployment.asr_engine import ASREngine
    torch.set_num_threads(4)
    models=joblib.load(local/'models.joblib');selected=load_json(local/'selected.json')
    examples=load_json(ROOT/base['data_dir']/'examples.json');by_session={}
    for e in examples:
        if e['split']=='evaluation' and e['kind']=='conversation':by_session.setdefault(e['session'],e)
    chosen=list(by_session.values())[:args.items]
    if not chosen:raise ValueError('Empty runtime workload')
    start=time.perf_counter();frontend=LocalFrontends(base)
    engine=ASREngine(root=ROOT,attention=base['asr']['attention'],max_new_tokens=base['asr']['max_new_tokens'],
        chunk_mode=base['asr']['chunk_mode'],chunk_seconds=base['asr']['chunk_seconds'],chunk_overlap_seconds=base['asr']['chunk_overlap_seconds'])
    frontend.sync();load_seconds=time.perf_counter()-start
    threshold=load_json(ROOT/base['results_dir']/'thresholds.json')['methods']['wesep_verify']['selected']
    setup=[]
    for e in chosen:
        frontend.sync();start=time.perf_counter();frontend.enrollment(ROOT/e['enrollment']['audio']);frontend.sync()
        setup.append({'session':e['session'],'seconds':time.perf_counter()-start})
    warm=sf.read(ROOT/chosen[0]['audio'],dtype='float32')[0]
    routed,skip=runtime_route(frontend,warm,ROOT/chosen[0]['enrollment']['audio'],models,selected,c['primary_seed'],c,threshold)
    engine.transcribe_batch([routed],['Chinese'],[''])
    jobs=[(e,seed) for e in chosen for seed in [None]+c['training_seeds']]
    np.random.default_rng(42).shuffle(jobs);records=[]
    for i,(e,seed) in enumerate(jobs):
        frontend.sync();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
        wave=sf.read(ROOT/e['audio'],dtype='float32')[0]
        routed,skip=runtime_route(frontend,wave,ROOT/e['enrollment']['audio'],models,selected,seed,c,threshold)
        frontend.sync();mid=time.perf_counter()
        if not skip:engine.transcribe_batch([routed],['Chinese'],[''])
        frontend.sync();end=time.perf_counter()
        name='wesep_verify_zero_guard' if seed is None else 'stage3_combined_seed'+str(seed)
        records.append({'source_id':e['id'],'session':e['session'],'method':name,'audio_seconds':len(wave)/16000,
            'frontend_seconds':mid-start,'asr_seconds':end-mid,'end_to_end_seconds':end-start,'asr_skipped':skip,
            'peak_allocated_mb':torch.cuda.max_memory_allocated()/2**20,'peak_reserved_mb':torch.cuda.max_memory_reserved()/2**20})
        dump_json(local/'timing_partial.json',records)
        print('STAGE3 TIMING',i+1,'/',len(jobs),name,round(end-start,3),flush=True)
    groups=defaultdict(list)
    for r in records:groups[r['method']].append(r)
    summary=[]
    for method,rr in sorted(groups.items()):
        summary.append({'method':method,'n':len(rr),'p50_seconds':float(np.percentile([r['end_to_end_seconds'] for r in rr],50)),
            'p95_seconds':float(np.percentile([r['end_to_end_seconds'] for r in rr],95)),
            'rtf':sum(r['end_to_end_seconds'] for r in rr)/sum(r['audio_seconds'] for r in rr),
            'peak_allocated_mb':max(r['peak_allocated_mb'] for r in rr),'peak_reserved_mb':max(r['peak_reserved_mb'] for r in rr)})
    write_csv(public/'end_to_end_timing.csv',summary)
    dump_json(public/'end_to_end_timing.json',{'records':records,'summary':summary,'model_load_seconds':load_seconds,
        'enrollment_setup':setup,'gpu':torch.cuda.get_device_name(0),'source_sha256':file_hash(Path(__file__)),
        'models_sha256':file_hash(local/'models.joblib'),'selection_sha256':file_hash(local/'selected.json'),
        'scope':'Same 12 session conversation targets, warm co-resident frontends and ASR, batch one, random method order, uncached feature extraction and disk read included. Enrollment prepared separately. Offline 2-second contexts.'})
    times=[]
    for r in d['rows']:
        xx=x[r['start']:r['end']]
        for seed in c['training_seeds']:
            for _ in range(3):
                start=time.perf_counter();m=models[str(seed)];fp=p1(m['activity'],xx)
                wp=p1(m['window'],aggregate_features(xx,fp,r['spans']).reshape(1,-1))[0]
                conservative_intervals([[0,r['duration']]],r['spans'],fp,xx,selected['seeds'][str(seed)]['policy']['segment_cut'],c)
                times.append(time.perf_counter()-start)
    dump_json(public/'cpu_routing_timing.json',{'p50_ms':float(np.percentile(times,50)*1000),
        'p95_ms':float(np.percentile(times,95)*1000),'observations':len(times),
        'scope':'Cached-feature CPU activity/window heads and interval routing. Excludes waveform I/O, ECAPA, WeSep and ASR.'})
    print('TIMING COMPLETE',flush=True)

if __name__=='__main__':main()
