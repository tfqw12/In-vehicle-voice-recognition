"""Batch-1 fresh-feature latency for Stage-2 models and frozen baseline."""
import argparse
from collections import defaultdict
from pathlib import Path
import sys
import time
import numpy as np
import soundfile as sf
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.target_benchmark.protocol import dump_json,load_json,mask_audio,file_hash
from scripts.target_benchmark.frontends import LocalFrontends,gate_intervals,score_features
from scripts.target_benchmark.stage2 import (paths,frame_features,probabilities,
    aggregate_features,route_wave)


def runtime_route(frontend,wave,enrollment,models,frozen,method,verify_threshold):
    extracted=frontend.extract(wave,enrollment)[0]
    ef,_=frontend.features(extracted,use_cache=False,representation='frame')
    emb=frontend.enrollment(enrollment)
    kept=gate_intervals(ef,score_features(ef,emb,'frame'),verify_threshold,'frame')
    verified=mask_audio(extracted,kept)
    if method=='wesep_verify':return verified,False
    rf,_=frontend.features(wave,use_cache=False,representation='frame')
    x,spans=frame_features(rf,ef,emb,wave,extracted,sf.info(enrollment).duration)
    m=models[frozen['primary_model']];p=probabilities(m['model'],m['calibrator'],x)
    if method=='calibrated_window':
        m=models['window_presence'];wx=aggregate_features(x,p,spans)
        accept=probabilities(m['model'],m['calibrator'],wx.reshape(1,-1))[0]>=frozen['window_presence']['threshold']
        return (verified if accept else np.zeros_like(verified)),not accept
    return route_wave(extracted,verified,p,spans,frozen[frozen['primary_model']]['threshold'],method)[0],False


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config',type=Path,default=ROOT/'configs/target_speaker_stage2.json')
    ap.add_argument('--items',type=int,default=12);args=ap.parse_args()
    if args.items<1:raise ValueError('Positive workload required')
    c=load_json(args.config);base,local,public=paths(c)
    import joblib
    import torch
    from deployment.asr_engine import ASREngine
    torch.set_num_threads(4)
    models=joblib.load(local/'models.joblib');frozen=load_json(local/'frozen.json')
    examples=load_json(ROOT/base['data_dir']/'examples.json')
    per_session={}
    for e in examples:
        if e['split']=='evaluation' and e['kind']=='conversation':per_session.setdefault(e['session'],e)
    chosen=list(per_session.values())[:args.items]
    start=time.perf_counter();frontend=LocalFrontends(base)
    engine=ASREngine(root=ROOT,attention=base['asr']['attention'],max_new_tokens=base['asr']['max_new_tokens'],
        chunk_mode=base['asr']['chunk_mode'],chunk_seconds=base['asr']['chunk_seconds'],chunk_overlap_seconds=base['asr']['chunk_overlap_seconds'])
    frontend.sync();load_seconds=time.perf_counter()-start
    verify_threshold=load_json(ROOT/base['results_dir']/'thresholds.json')['methods']['wesep_verify']['selected']
    setup=[]
    for e in chosen:
        frontend.sync();start=time.perf_counter();frontend.enrollment(ROOT/e['enrollment']['audio']);frontend.sync()
        setup.append({'session':e['session'],'seconds':time.perf_counter()-start})
    warm=sf.read(ROOT/chosen[0]['audio'],dtype='float32')[0]
    prepared,_=runtime_route(frontend,warm,ROOT/chosen[0]['enrollment']['audio'],models,frozen,'segment_router',verify_threshold)
    engine.transcribe_batch([prepared],['Chinese'],[''])
    jobs=[(e,m) for e in chosen for m in ('wesep_verify','calibrated_window','segment_mlp','segment_router')]
    np.random.default_rng(42).shuffle(jobs);records=[]
    for i,(e,method) in enumerate(jobs):
        frontend.sync();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
        wave=sf.read(ROOT/e['audio'],dtype='float32')[0]
        prepared,rejected=runtime_route(frontend,wave,ROOT/e['enrollment']['audio'],models,frozen,method,verify_threshold)
        frontend.sync();front_end=time.perf_counter()
        if not rejected:engine.transcribe_batch([prepared],['Chinese'],[''])
        frontend.sync();end=time.perf_counter()
        records.append({'source_id':e['id'],'session':e['session'],'method':method,
            'audio_seconds':len(wave)/16000,'frontend_seconds':front_end-start,'asr_seconds':end-front_end,
            'end_to_end_seconds':end-start,'asr_skipped':rejected,
            'peak_allocated_mb':torch.cuda.max_memory_allocated()/2**20,
            'peak_reserved_mb':torch.cuda.max_memory_reserved()/2**20})
        dump_json(local/'timing_partial.json',records)
        print('STAGE2 TIMING',i+1,'/',len(jobs),method,round(end-start,3),flush=True)
    grouped=defaultdict(list)
    for r in records:grouped[r['method']].append(r)
    summary=[]
    for method,v in grouped.items():
        summary.append({'method':method,'n':len(v),'p50_seconds':float(np.percentile([r['end_to_end_seconds'] for r in v],50)),
            'p95_seconds':float(np.percentile([r['end_to_end_seconds'] for r in v],95)),
            'rtf':sum(r['end_to_end_seconds'] for r in v)/sum(r['audio_seconds'] for r in v),
            'peak_allocated_mb':max(r['peak_allocated_mb'] for r in v),'peak_reserved_mb':max(r['peak_reserved_mb'] for r in v)})
    from scripts.target_benchmark.analyze import write_csv
    write_csv(public/'end_to_end_timing.csv',summary)
    dump_json(public/'end_to_end_timing.json',{'records':records,'summary':summary,'model_load_seconds':load_seconds,
        'enrollment_setup':setup,'gpu':torch.cuda.get_device_name(0),'source_sha256':file_hash(Path(__file__)),
        'models_sha256':frozen['models_sha256'],'workload':'One conversation target from each evaluation session. Warm co-resident models, randomized method order, batch 1, disk read and uncached feature extraction included. Enrollment embeddings prepared before timing. GPU cache emptied before each request.',
        'latency_scope':'Offline 2-second speaker contexts. Streaming lookahead and model load are separate.'})
    print('TIMING COMPLETE',flush=True)
if __name__=='__main__':main()
