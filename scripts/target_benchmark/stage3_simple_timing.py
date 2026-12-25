"""Paired fresh-runtime study for exact-zero and cosine-run rules."""
from collections import defaultdict
from pathlib import Path
import time
import numpy as np
import soundfile as sf
from scripts.target_benchmark.protocol import load_json,dump_json,mask_audio,file_hash
from scripts.target_benchmark.stage2 import ROOT,paths
from scripts.target_benchmark.stage3 import conservative_intervals
from scripts.target_benchmark.frontends import LocalFrontends,gate_intervals,score_features
from scripts.target_benchmark.analyze import write_csv


def route(frontend,wave,enrollment,mode,threshold,c):
    extracted=frontend.extract(wave,enrollment)[0]
    ef,_=frontend.features(extracted,use_cache=False,representation='frame');emb=frontend.enrollment(enrollment)
    kept=gate_intervals(ef,score_features(ef,emb,'frame'),threshold,'frame')
    if mode=='cosine_run_zero_guard':
        rf,_=frontend.features(wave,use_cache=False,representation='frame')
        spans=rf['frame_spans'][:,2:4];xx=np.zeros((len(spans),12),np.float32)
        xx[:,0]=rf['frame_emb']@emb;xx[:,1]=ef['frame_emb']@emb
        xx[:,10]=np.linalg.norm(ef['frame_emb'],axis=1)>.1
        kept=conservative_intervals(kept,spans,np.zeros(len(spans)),xx,.3,c)
    out=mask_audio(extracted,kept)
    return out,not bool(np.any(out))


def main():
    c=load_json(ROOT/'configs/target_speaker_stage3.json');base,local,public=paths(c);sp=public/'simple_control'
    import torch
    from deployment.asr_engine import ASREngine
    torch.set_num_threads(4);by_session={}
    for e in load_json(ROOT/base['data_dir']/'examples.json'):
        if e['split']=='evaluation' and e['kind']=='conversation':by_session.setdefault(e['session'],e)
    chosen=list(by_session.values());start=time.perf_counter();frontend=LocalFrontends(base)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    engine=ASREngine(root=ROOT,attention=base['asr']['attention'],max_new_tokens=base['asr']['max_new_tokens'],
        chunk_mode=base['asr']['chunk_mode'],chunk_seconds=base['asr']['chunk_seconds'],chunk_overlap_seconds=base['asr']['chunk_overlap_seconds'])
    frontend.sync();load_seconds=time.perf_counter()-start;setup=[]
    for e in chosen:
        frontend.sync();start=time.perf_counter();frontend.enrollment(ROOT/e['enrollment']['audio']);frontend.sync()
        setup.append({'session':e['session'],'seconds':time.perf_counter()-start})
    threshold=load_json(ROOT/base['results_dir']/'thresholds.json')['methods']['wesep_verify']['selected']
    warm=sf.read(ROOT/chosen[0]['audio'],dtype='float32')[0]
    out,_=route(frontend,warm,ROOT/chosen[0]['enrollment']['audio'],'cosine_run_zero_guard',threshold,c)
    engine.transcribe_batch([out],['Chinese'],[''])
    jobs=[(e,mode) for e in chosen for mode in ('wesep_verify_zero_guard','cosine_run_zero_guard')]
    np.random.default_rng(42).shuffle(jobs);records=[]
    for i,(e,mode) in enumerate(jobs):
        frontend.sync();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
        wave=sf.read(ROOT/e['audio'],dtype='float32')[0]
        out,skip=route(frontend,wave,ROOT/e['enrollment']['audio'],mode,threshold,c)
        frontend.sync();mid=time.perf_counter()
        if not skip:engine.transcribe_batch([out],['Chinese'],[''])
        frontend.sync();end=time.perf_counter()
        records.append({'source_id':e['id'],'method':mode,'audio_seconds':len(wave)/16000,
            'frontend_seconds':mid-start,'asr_seconds':end-mid,'end_to_end_seconds':end-start,'asr_skipped':skip,
            'peak_allocated_mb':torch.cuda.max_memory_allocated()/2**20,'peak_reserved_mb':torch.cuda.max_memory_reserved()/2**20})
        dump_json(local/'simple_control/timing_partial.json',records)
        print('SIMPLE TIMING',i+1,'/',len(jobs),mode,round(end-start,3),flush=True)
    groups=defaultdict(list)
    for r in records:groups[r['method']].append(r)
    summary=[]
    for mode,rr in sorted(groups.items()):
        summary.append({'method':mode,'n':len(rr),'p50_seconds':float(np.percentile([r['end_to_end_seconds'] for r in rr],50)),
            'p95_seconds':float(np.percentile([r['end_to_end_seconds'] for r in rr],95)),
            'rtf':sum(r['end_to_end_seconds'] for r in rr)/sum(r['audio_seconds'] for r in rr),
            'peak_allocated_mb':max(r['peak_allocated_mb'] for r in rr),'peak_reserved_mb':max(r['peak_reserved_mb'] for r in rr)})
    write_csv(sp/'end_to_end_timing.csv',summary)
    dump_json(sp/'end_to_end_timing.json',{'summary':summary,'records':records,'model_load_seconds':load_seconds,'enrollment_setup':setup,
        'source_sha256':file_hash(__file__),'gpu':torch.cuda.get_device_name(0),
        'backend':{'cudnn_benchmark':torch.backends.cudnn.benchmark,'cudnn_deterministic':torch.backends.cudnn.deterministic,
            'matmul_allow_tf32':torch.backends.cuda.matmul.allow_tf32,'cudnn_allow_tf32':torch.backends.cudnn.allow_tf32},
        'scope':'Separate paired 12-session batch-one study with fixed cuDNN settings. Disk and uncached features included. Enrollment prepared separately. Offline 2-second contexts. Timing outputs are separate from frozen quality hypotheses.'})
    print('SIMPLE TIMING COMPLETE',flush=True)

if __name__=='__main__':main()
