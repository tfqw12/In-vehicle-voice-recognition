"""Measure actual offline frontend-to-text latency with co-resident models."""
from __future__ import annotations
import argparse
from collections import defaultdict
from pathlib import Path
import sys
import time
import numpy as np
import soundfile as sf

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.target_benchmark.frontends import LocalFrontends,gate_intervals,score_features
from scripts.target_benchmark.protocol import dump_json,evenly_select,fingerprint,load_json,mask_audio,percentile


def apply_frontend(frontend,wave,enrollment,method,thresholds):
    if method=='raw':return wave
    if method=='wesep':return frontend.extract(wave,enrollment)[0]
    if method=='wesep_verify':
        extracted=frontend.extract(wave,enrollment)[0]
        features,_=frontend.features(extracted,use_cache=False,representation='frame')
        scores=score_features(features,frontend.enrollment(enrollment),'frame')
        spans=gate_intervals(features,scores,thresholds[method]['selected'],'frame')
        return mask_audio(extracted,spans)
    representation={'vad':'vad','speaker_gate':'segment','target_vad':'frame'}[method]
    features,_=frontend.features(wave,use_cache=False,representation=representation)
    if method=='vad':return mask_audio(wave,features['vad'])
    mode='segment' if method=='speaker_gate' else 'frame'
    scores=score_features(features,frontend.enrollment(enrollment),mode)
    spans=gate_intervals(features,scores,thresholds[method]['selected'],mode)
    return mask_audio(wave,spans)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,default=ROOT/'configs/target_speaker_v1.json')
    p.add_argument('--items',type=int,default=12)
    p.add_argument('--repeats',type=int,default=1)
    args=p.parse_args()
    if args.items<1 or args.repeats<1:raise ValueError('Positive items and repeats required')
    c=load_json(args.config);out=ROOT/c['results_dir'];public=ROOT/c['public_dir']
    examples=load_json(ROOT/c['data_dir']/'examples.json')
    per_session={}
    for row in examples:
        if row['kind']=='conversation':per_session.setdefault(row['session'],row)
    selected=evenly_select(list(per_session.values()),args.items)
    methods=['raw','vad','speaker_gate','target_vad','wesep','wesep_verify']
    thresholds=load_json(out/'thresholds.json')['methods']
    import torch
    from deployment.asr_engine import ASREngine
    start=time.perf_counter();frontend=LocalFrontends(c)
    engine=ASREngine(root=ROOT,attention=c['asr']['attention'],max_new_tokens=c['asr']['max_new_tokens'],chunk_mode=c['asr']['chunk_mode'],
                     chunk_seconds=c['asr']['chunk_seconds'],chunk_overlap_seconds=c['asr']['chunk_overlap_seconds'])
    load_seconds=time.perf_counter()-start
    registration_setup=[]
    for row in selected:
        frontend.sync();start=time.perf_counter();frontend.enrollment(ROOT/row['enrollment']['audio']);frontend.sync()
        registration_setup.append({'source_id':row['id'],'seconds':time.perf_counter()-start})
    warm=sf.read(ROOT/selected[0]['audio'],dtype='float32')[0]
    frontend.features(warm[:min(len(warm),32000)],use_cache=False)
    frontend.extract(warm[:min(len(warm),32000)],ROOT/selected[0]['enrollment']['audio'])
    engine.transcribe_batch([warm],['Chinese'],[''])
    jobs=[(row,method,repeat) for repeat in range(args.repeats) for row in selected for method in methods]
    rng=np.random.default_rng(c['seed']);rng.shuffle(jobs)
    records=[]
    for i,(row,method,repeat) in enumerate(jobs):
        frontend.sync();torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
        wave=sf.read(ROOT/row['audio'],dtype='float32')[0]
        after_read=time.perf_counter()
        prepared=apply_frontend(frontend,wave,ROOT/row['enrollment']['audio'],method,thresholds)
        frontend.sync();after_frontend=time.perf_counter()
        result=engine.transcribe_batch([prepared],['Chinese'],[''])[0]
        frontend.sync();end=time.perf_counter()
        records.append({'source_id':row['id'],'session':row['session'],'split':row['split'],'method':method,'repeat':repeat,
                        'audio_seconds':len(wave)/16000,'read_seconds':after_read-start,
                        'frontend_seconds':after_frontend-after_read,'asr_seconds':end-after_frontend,
                        'end_to_end_seconds':end-start,'rtf':(end-start)/(len(wave)/16000),
                        'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_reserved_bytes':torch.cuda.max_memory_reserved(),
                        'prediction_characters':len(result['text'])})
        dump_json(out/'timing_partial.json',records)
        print('TIMING',i+1,'/',len(jobs),method,round(end-start,3),flush=True)
    summary=[]
    for method in methods:
        rows=[x for x in records if x['method']==method]
        summary.append({'method':method,'n':len(rows),'latency_p50_seconds':percentile([x['end_to_end_seconds'] for x in rows],50),
                        'latency_p95_seconds':percentile([x['end_to_end_seconds'] for x in rows],95),
                        'aggregate_rtf':sum(x['end_to_end_seconds'] for x in rows)/sum(x['audio_seconds'] for x in rows),
                        'mean_frontend_seconds':float(np.mean([x['frontend_seconds'] for x in rows])),
                        'peak_allocated_bytes':max(x['peak_allocated_bytes'] for x in rows)})
    report={'config_sha256':fingerprint(c),'gpu':torch.cuda.get_device_name(0),'load_seconds':load_seconds,'registration_setup':registration_setup,
            'methods':summary,'records':records,'batch_size':1,'feature_cache_used':False,
            'protocol':'Offline local-file to final text. Both models resident. Enrollment embeddings prepared once. Fixed-seed interleaved method order.',
            'scope':'Single pass by default. P95 summarizes the selected workload. Streaming and service queueing are separate future measurements.'}
    dump_json(public/'timing_summary.json',report)
    print('TIMING COMPLETE',len(records),flush=True)


if __name__=='__main__':main()
