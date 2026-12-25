"""Paired batch-one runtime for frozen raw fallback and its two cosine controls."""
from __future__ import annotations
import argparse
from collections import defaultdict
import time
import numpy as np
import soundfile as sf
from scripts.target_benchmark.protocol import ROOT,load_json,dump_json,file_hash,mask_audio,intersection_seconds
from scripts.target_benchmark.stage2 import paths,frame_features
from scripts.target_benchmark.frontends import LocalFrontends,gate_intervals,score_features
from scripts.target_benchmark.stage4 import route_intervals
from scripts.target_benchmark.stage5 import split_islands,crop_span
from scripts.target_benchmark.stage5_raw import config,raw_wave
from scripts.target_benchmark.analyze import write_csv


def route(frontend,raw,enrollment,mode,threshold,c,hardc):
    ew=frontend.extract(raw,enrollment)[0]
    rf,_=frontend.features(raw,use_cache=False,representation='frame')
    ef,_=frontend.features(ew,use_cache=False,representation='frame');emb=frontend.enrollment(enrollment)
    parent=gate_intervals(ef,score_features(ef,emb,'frame'),threshold,'frame')
    xx,spans=frame_features(rf,ef,emb,raw,ew,len(sf.read(enrollment,dtype='float32')[0])/16000)
    name='cosine_original' if mode=='cosine_original' else 'cosine_025'
    variant=next(v for v in hardc['variants'] if v['name']==name)
    kept=route_intervals(parent,spans,xx,variant,hardc);out=mask_audio(ew,kept)
    if mode not in ('cosine_original','hard_025'):
        islands=[];vad=rf['vad']
        if c['version'].startswith('stage5_low_vad_'):
            from silero_vad import get_speech_timestamps
            variant=next(v for v in c['variants'] if v['name']==mode)
            stamps=get_speech_timestamps(frontend.torch.from_numpy(raw.copy()),frontend.extractor.vad,sampling_rate=16000,threshold=variant['vad_threshold'],min_speech_duration_ms=c['min_speech_duration_ms'],min_silence_duration_ms=c['min_silence_duration_ms'],speech_pad_ms=c['speech_pad_ms'])
            vad=[[s['start']/16000,s['end']/16000] for s in stamps]
        for a,b,whole in split_islands(vad,c['island_max_seconds']):
            lo,hi=crop_span(a,b,len(raw)/16000,c['minimum_embedding_seconds']);re=frontend.embedding(raw[round(lo*16000):round(hi*16000)])
            islands.append(dict(start=a,end=b,island_seconds=whole,raw_available=bool(np.linalg.norm(re)>.1),raw_cosine=float(re@emb),extracted_vad_fraction=intersection_seconds(ef['vad'],a,b)/(b-a)))
        variant=next(v for v in c['variants'] if v['name']==mode);out,_=raw_wave(raw,out,ew,islands,variant,c)
    return out,not bool(np.any(out))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--low-vad',action='store_true');args=parser.parse_args()
    if args.low_vad:
        from scripts.target_benchmark.stage5_low_vad import config as low_config
        c=low_config()
    else:c=config()
    base,local,public=paths(c);selected=load_json(local/'selected.json')
    if selected['rescue'] is None:
        dump_json(public/'timing_not_selected.json',dict(status='skipped',reason='No novel rule selected on development.'))
        print('No selected rule for timing.',flush=True);return
    names=selected['evaluate_variants'];hardc=load_json(ROOT/c['control_config'])
    import torch
    from deployment.asr_engine import ASREngine
    torch.set_num_threads(4);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    by={}
    for e in load_json(ROOT/base['data_dir']/'examples.json'):
        if e['split']=='evaluation' and e['kind']=='conversation':by.setdefault(e['session'],e)
    chosen=list(by.values());start=time.perf_counter();frontend=LocalFrontends(base)
    engine=ASREngine(root=ROOT,attention=base['asr']['attention'],max_new_tokens=base['asr']['max_new_tokens'],chunk_mode=base['asr']['chunk_mode'],chunk_seconds=base['asr']['chunk_seconds'],chunk_overlap_seconds=base['asr']['chunk_overlap_seconds'])
    frontend.sync();model_load=time.perf_counter()-start;setup=[]
    for e in chosen:
        frontend.sync();start=time.perf_counter();frontend.enrollment(ROOT/e['enrollment']['audio']);frontend.sync();setup.append(dict(session=e['session'],seconds=time.perf_counter()-start))
    threshold=load_json(ROOT/base['results_dir']/'thresholds.json')['methods']['wesep_verify']['selected']
    raw=sf.read(ROOT/chosen[0]['audio'],dtype='float32')[0]
    out,_=route(frontend,raw,ROOT/chosen[0]['enrollment']['audio'],selected['rescue'],threshold,c,hardc)
    engine.transcribe_batch([out],['Chinese'],['']);jobs=[(e,n) for e in chosen for n in names];np.random.default_rng(42).shuffle(jobs);records=[]
    for i,(e,n) in enumerate(jobs):
        frontend.sync();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
        raw=sf.read(ROOT/e['audio'],dtype='float32')[0];out,skip=route(frontend,raw,ROOT/e['enrollment']['audio'],n,threshold,c,hardc)
        frontend.sync();mid=time.perf_counter()
        if not skip:engine.transcribe_batch([out],['Chinese'],[''])
        frontend.sync();end=time.perf_counter()
        records.append(dict(source_id=e['id'],method=n,audio_seconds=len(raw)/16000,frontend_seconds=mid-start,asr_seconds=end-mid,end_to_end_seconds=end-start,asr_skipped=skip,peak_allocated_mb=torch.cuda.max_memory_allocated()/2**20,peak_reserved_mb=torch.cuda.max_memory_reserved()/2**20))
        dump_json(local/'timing_partial.json',records);print('STAGE5 TIMING',i+1,'/',len(jobs),n,round(end-start,3),flush=True)
    groups=defaultdict(list)
    for r in records:groups[r['method']].append(r)
    summary=[]
    for n,rr in sorted(groups.items()):
        summary.append(dict(method=n,n=len(rr),p50_seconds=float(np.percentile([r['end_to_end_seconds'] for r in rr],50)),p95_seconds=float(np.percentile([r['end_to_end_seconds'] for r in rr],95)),rtf=sum(r['end_to_end_seconds'] for r in rr)/sum(r['audio_seconds'] for r in rr),peak_allocated_mb=max(r['peak_allocated_mb'] for r in rr),peak_reserved_mb=max(r['peak_reserved_mb'] for r in rr)))
    write_csv(public/'end_to_end_timing.csv',summary)
    dump_json(public/'end_to_end_timing.json',dict(summary=summary,records=records,model_load_seconds=model_load,enrollment_setup=setup,source_sha256=file_hash(__file__),gpu=torch.cuda.get_device_name(0),backend=dict(cudnn_benchmark=torch.backends.cudnn.benchmark,cudnn_deterministic=torch.backends.cudnn.deterministic),scope='Paired 12-session offline batch-one fresh-runtime workload. Includes disk read, extraction, uncached frame features, local raw re-embedding and ASR. Enrollment precomputed. 2s context plus full-island lookahead. Timing outputs are separate from batch-four cached quality hypotheses.'))

if __name__=='__main__':main()
