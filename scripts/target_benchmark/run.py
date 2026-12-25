"""Run cached quality inference with explicit batch timing and content deduplication."""
from __future__ import annotations
import argparse
import hashlib
import importlib.metadata
from pathlib import Path
import platform
import sys
import time
import numpy as np
import soundfile as sf

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.target_benchmark.protocol import dump_json,file_hash,fingerprint,load_json


def audio_key(path,signature):
    wave,rate=sf.read(path,dtype='float32')
    if rate!=16000 or wave.ndim!=1 or not np.isfinite(wave).all():raise ValueError('Expected finite mono 16 kHz audio')
    return hashlib.sha256(signature.encode()+wave.tobytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,default=ROOT/'configs/target_speaker_v1.json')
    p.add_argument('--batch-size',type=int,default=4)
    p.add_argument('--limit',type=int)
    a=p.parse_args()
    if a.batch_size<1:raise ValueError('Positive batch size required')
    c=load_json(a.config);out=ROOT/c['results_dir'];tasks=load_json(out/'tasks.json')
    if load_json(ROOT/c['data_dir']/'protocol.json')['config_sha256']!=fingerprint(c):raise ValueError('Protocol mismatch')
    model=ROOT/'models/qwen3-asr-0.6b-hf'
    model_files={path.name:file_hash(path) for path in sorted(model.iterdir()) if path.is_file() and path.suffix in ('.safetensors','.json','.jinja')}
    source_files={name:file_hash(ROOT/name) for name in ['deployment/asr_engine.py','deployment/chunking.py','scripts/compare_audio.py']}
    signature=fingerprint({'model':model_files,'config':c['asr'],'language':'Chinese','context':'','precision':'fp16',
                           'engine_sources':source_files,'batch_size':a.batch_size})
    cache=out/'asr_cache';cache.mkdir(exist_ok=True)
    unique={};keys={}
    for task in tasks:
        key=audio_key(ROOT/task['audio'],signature)
        keys[task['id']]=key
        unique.setdefault(key,task)
    dump_json(out/'asr_index.json',{'signature':signature,'task_keys':keys,'unique_inputs':len(unique),
              'model_sha256':model_files,'engine_source_sha256':source_files,'batch_size':a.batch_size,
              'interpretation':'Identical float32 waveforms share inference; scoring is per target task. Batch wall times describe throughput.'})
    pending=[(key,task) for key,task in unique.items() if not (cache/f'{key}.json').exists()]
    pending.sort(key=lambda x:(round(x[1]['duration'],1),x[0]))
    if a.limit:pending=pending[:a.limit]
    print('Quality tasks',len(tasks),'unique',len(unique),'pending',len(pending),flush=True)
    if pending:
        import torch
        from deployment.asr_engine import ASREngine
        torch.cuda.reset_peak_memory_stats()
        load_start=time.perf_counter()
        engine=ASREngine(root=ROOT,attention=c['asr']['attention'],max_new_tokens=c['asr']['max_new_tokens'],chunk_mode=c['asr']['chunk_mode'],
                         chunk_seconds=c['asr']['chunk_seconds'],chunk_overlap_seconds=c['asr']['chunk_overlap_seconds'])
        load_seconds=time.perf_counter()-load_start
        warm=sf.read(ROOT/pending[0][1]['audio'],dtype='float32')[0]
        engine.transcribe_batch([warm],['Chinese'],[''])
        run_start=time.perf_counter();batches=[]
        for offset in range(0,len(pending),a.batch_size):
            group=pending[offset:offset+a.batch_size]
            start=time.perf_counter()
            waves=[sf.read(ROOT/task['audio'],dtype='float32')[0] for _,task in group]
            torch.cuda.synchronize();infer_start=time.perf_counter()
            results=engine.transcribe_batch(waves,['Chinese']*len(waves),['']*len(waves))
            torch.cuda.synchronize();end=time.perf_counter()
            batch={'keys':[key for key,_ in group],'wall_seconds':end-start,'inference_seconds':end-infer_start,
                   'audio_seconds':sum(len(w)/16000 for w in waves),'batch_size':len(group)}
            batches.append(batch)
            for (key,task),result in zip(group,results):
                dump_json(cache/f'{key}.json',{'key':key,'signature':signature,'result':result,'batch':batch})
            if offset%(a.batch_size*5)==0:print('ASR',min(offset+a.batch_size,len(pending)),'/',len(pending),'elapsed',round(end-run_start,1),flush=True)
        versions={}
        for name in ('torch','torchaudio','transformers','numpy','soundfile','silero-vad','wesep','wespeaker'):
            try:versions[name]=importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:versions[name]='source checkout'
        run={'signature':signature,'load_seconds':load_seconds,'run_wall_seconds':time.perf_counter()-run_start,
             'batches':batches,'versions':versions,'python':platform.python_version(),'platform':platform.platform(),
             'gpu':torch.cuda.get_device_name(0),'peak_allocated_bytes':torch.cuda.max_memory_allocated(),
             'peak_reserved_bytes':torch.cuda.max_memory_reserved(),'pending_at_start':len(pending)}
        dump_json(out/f'quality_run_{time.time_ns()}.json',run)
    predictions=[]
    for task in tasks:
        path=cache/f"{keys[task['id']]}.json"
        if not path.exists():continue
        saved=load_json(path)
        predictions.append({**task,'cache_key':keys[task['id']],'prediction':saved['result']['text'],
                            'token_cap_hit':saved['result']['token_cap_hit'],'batch_timing':saved['batch']})
    dump_json(out/'predictions.json',predictions)
    print('QUALITY COMPLETE',len(predictions),'/',len(tasks),flush=True)
    if len(predictions)!=len(tasks):raise SystemExit('Incomplete quality workload, rerun to resume')


if __name__=='__main__':main()
