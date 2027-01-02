"""Run the frozen Stage 7 local target-speaker benchmark.

The local task and prediction files may contain reference text and are kept under
results/local. Public output contains only aggregate metrics and hashes.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, time
from pathlib import Path
import sys
import numpy as np
import soundfile as sf
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.evaluate import edit_counts
from scripts.target_benchmark.protocol import canonical, dump_json, file_hash, merge_intervals
from scripts.target_benchmark.frontends import LocalFrontends, gate_intervals, score_features
from scripts.target_benchmark.stage2 import frame_features
from scripts.target_benchmark.stage4 import route_intervals
from scripts.target_benchmark.stage5 import split_islands, crop_span
from scripts.target_benchmark.stage5_raw import config as raw_config, raw_wave

GATE_SECONDS=0.1

def summarize(rows):
    groups={}
    for r in rows: groups.setdefault((r['method'],r['kind'],r['registration']),[]).append(r)
    out=[]
    for key,items in sorted(groups.items()):
        refs=sum(x['reference_units'] for x in items); s=sum(x['substitutions'] for x in items); d=sum(x['deletions'] for x in items); ins=sum(x['insertions'] for x in items)
        empty=[x for x in items if x['reference_units']==0]
        out.append({'method':key[0],'kind':key[1],'registration':key[2],'tasks':len(items),'reference_units':refs,'substitutions':s,'deletions':d,'insertions':ins,'errors':s+d+ins,'cer':(s+d+ins)/refs if refs else None,'nonempty_output':sum(x['hypothesis_units']>0 for x in empty),'empty_reference_tasks':len(empty),'empty_ref_nonempty_rate':sum(x['hypothesis_units']>0 for x in empty)/len(empty) if empty else None,'output_units_on_empty_ref':sum(x['hypothesis_units'] for x in empty),'median_route_seconds':float(np.median([x['route_seconds'] for x in items])),'p95_route_seconds':float(np.percentile([x['route_seconds'] for x in items],95))})
    return out

def activity_score(frontend,wave,enroll):
    feat,_=frontend.features(wave)
    emb=frontend.enrollment(enroll)
    intervals=gate_intervals(feat,score_features(feat,emb,'frame'),0.1,'frame')
    return float(sum(b-a for a,b in merge_intervals(intervals))), intervals

def route_pair(frontend, raw, enrollment, c, hardc, *, details=None):
    """Compute hard_025 and raw_all_03 from one extraction/features pass."""
    ew=frontend.extract(raw,enrollment)[0]
    rf,_=frontend.features(raw,use_cache=True,representation='frame')
    ef,_=frontend.features(ew,use_cache=True,representation='frame')
    emb=frontend.enrollment(enrollment)
    parent=gate_intervals(ef,score_features(ef,emb,'frame'),0.1,'frame')
    xx,spans=frame_features(rf,ef,emb,raw,ew,len(sf.read(enrollment,dtype='float32')[0])/16000)
    hard_variant=next(v for v in hardc['variants'] if v['name']=='cosine_025')
    hard=__import__('scripts.target_benchmark.protocol',fromlist=['mask_audio']).mask_audio(ew,route_intervals(parent,spans,xx,hard_variant,hardc))
    islands=[]
    for a,b,whole in split_islands(rf['vad'],c['island_max_seconds']):
        lo,hi=crop_span(a,b,len(raw)/16000,c['minimum_embedding_seconds'])
        re=frontend.embedding(raw[round(lo*16000):round(hi*16000)])
        islands.append(dict(start=a,end=b,island_seconds=whole,raw_available=bool(np.linalg.norm(re)>.1),raw_cosine=float(re@emb),extracted_vad_fraction=float(sum(max(0.,min(y,b)-max(x,a)) for x,y in ef['vad'])/(b-a))))
    raw_variant=next(v for v in c['variants'] if v['name']=='raw_all_03')
    fallback,gain=raw_wave(raw,hard,ew,islands,raw_variant,c)
    activity_intervals=gate_intervals(rf,score_features(rf,emb,'frame'),0.1,'frame')
    activity=float(sum(b-a for a,b in merge_intervals(activity_intervals)))
    if details is not None:
        details.update(extracted=ew, islands=islands, vad=float(sum(b-a for a,b in rf['vad'])))
    return hard,fallback,activity

def patch_silero_jit_loader_for_windows_paths():
    """Load Silero's packaged TorchScript file through Python I/O on Windows."""
    import io
    import torch
    import silero_vad.model as silero_model

    def load_from_bytes(model_path, device=torch.device('cpu')):
        model=torch.jit.load(io.BytesIO(Path(model_path).read_bytes()),map_location=device)
        model.eval()
        return model

    silero_model.init_jit_model=load_from_bytes


def run(args):
    backend=getattr(args,'asr_backend','qwen')
    output_tag=getattr(args,'output_tag','')
    if backend=='whisper' and not output_tag: output_tag='whisper'
    local=ROOT/'results/local/target_speaker_v1/stage7'/args.split.lower()
    tasks=json.loads((local/'tasks.json').read_text(encoding='utf-8'))
    if args.max_tasks: tasks=tasks[:args.max_tasks]
    base=json.loads((ROOT/'configs/target_speaker_v1.json').read_text(encoding='utf-8'))
    c=raw_config(); hardc=json.loads((ROOT/c['control_config']).read_text(encoding='utf-8'))
    threshold_json=json.loads((ROOT/'results/public/target_speaker_v1/thresholds.json').read_text(encoding='utf-8'))
    tvad_threshold=float(threshold_json['methods']['target_vad']['selected'])
    import torch
    torch.set_num_threads(4); torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True
    patch_silero_jit_loader_for_windows_paths()
    frontend=LocalFrontends(base)
    engine=None
    pending=[]; score_cache={}; route_cache={}
    methods=('raw_all_03','raw_all_03_presence_gate') if backend=='whisper' else ('hard_025','raw_all_03','raw_all_03_presence_gate')
    for i,task in enumerate(tasks):
        raw_path=ROOT/task['audio']; wave=sf.read(raw_path,dtype='float32')[0]
        for registration,enroll_meta in task['registrations'].items():
            enroll=ROOT/enroll_meta['audio']
            cache_key=(task['source_id'],registration)
            if cache_key not in score_cache:
                feat,_=frontend.features(wave)
                emb=frontend.enrollment(enroll)
                intervals=gate_intervals(feat,score_features(feat,emb,'frame'),tvad_threshold,'frame')
                score_cache[cache_key]=(float(sum(b-a for a,b in merge_intervals(intervals))),intervals)
            activity,intervals=score_cache[cache_key]
            pair_key=(cache_key,'pair')
            if pair_key not in route_cache:
                start=time.perf_counter()
                hard_wave,raw_wave_out,activity=route_pair(frontend,wave,enroll,c,hardc)
                route_seconds=time.perf_counter()-start
                route_cache[pair_key]=(hard_wave,raw_wave_out,route_seconds,activity)
            hard_wave,raw_wave_out,route_seconds,activity=route_cache[pair_key]
            for method in methods:
                out=hard_wave if method=='hard_025' else raw_wave_out
                suppressed=method.endswith('presence_gate') and activity < GATE_SECONDS
                if suppressed: out=np.zeros_like(out)
                pending.append({'id':f"{task['source_id']}__{registration}__{method}",'task':task,'registration':registration,'method':method,'wave':out,'route_seconds':route_seconds,'activity_seconds':activity,'output_suppressed':suppressed})
        if i%10==0: print('routed',i+1,'/',len(tasks),flush=True)
    if engine is None:
        if backend=='whisper':
            engine=__import__('deployment.whisper_engine',fromlist=['WhisperEngine']).WhisperEngine(root=ROOT,max_new_tokens=base['asr']['max_new_tokens'])
        else:
            engine=__import__('deployment.asr_engine',fromlist=['ASREngine']).ASREngine(root=ROOT,attention=base['asr']['attention'],max_new_tokens=base['asr']['max_new_tokens'],chunk_mode=base['asr']['chunk_mode'],chunk_seconds=base['asr']['chunk_seconds'],chunk_overlap_seconds=base['asr']['chunk_overlap_seconds'])
    predictions={}; batch=4
    if backend=='whisper':
        unique={}; item_keys={}
        for item in pending:
            if np.any(item['wave']):
                key=hashlib.sha256(np.ascontiguousarray(item['wave']).view(np.uint8)).hexdigest()
                item_keys[item['id']]=key
                unique.setdefault(key,item)
            else:
                predictions[item['id']]={'text':'','token_cap_hit':False,'batch_inference_seconds':0.0}
        unique_items=list(unique.items())
        by_key={}
        for start in range(0,len(unique_items),batch):
            group=unique_items[start:start+batch]
            got=engine.transcribe_batch([item['wave'] for _,item in group],['Chinese']*len(group),['']*len(group))
            for (key,_),prediction in zip(group,got): by_key[key]=prediction
            print('decoded unique',min(start+batch,len(unique_items)),'/',len(unique_items),flush=True)
        for item in pending:
            if item['id'] in item_keys: predictions[item['id']]=by_key[item_keys[item['id']]]
    else:
        for start in range(0,len(pending),batch):
            group=pending[start:start+batch]; active=[x for x in group if np.any(x['wave'])]
            if active:
                got=engine.transcribe_batch([x['wave'] for x in active],['Chinese']*len(active),['']*len(active))
                for x,p in zip(active,got): predictions[x['id']]=p
            for x in group:
                predictions.setdefault(x['id'],{'text':'','token_cap_hit':False,'batch_inference_seconds':0.0})
            print('decoded',min(start+batch,len(pending)),'/',len(pending),flush=True)
    rows=[]
    for item in pending:
        task=item['task']; pred=predictions[item['id']]; ref=canonical(task['reference']); hyp=canonical(pred['text']); counts=edit_counts(ref,hyp)
        rows.append({'source_id':task['source_id'],'session':task['session'],'speaker':task['speaker'],'kind':task['kind'],'registration':item['registration'],'method':item['method'],'duration':task['duration'],'activity_seconds':item['activity_seconds'],'output_suppressed':item['output_suppressed'],'reference_units':counts['reference_units'],'hypothesis_units':len(hyp),'substitutions':counts['substitutions'],'deletions':counts['deletions'],'insertions':counts['insertions'],'errors':counts['errors'],'route_seconds':item['route_seconds'],'asr_seconds':pred.get('batch_inference_seconds',0.0),'token_cap_hit':bool(pred.get('token_cap_hit',False))})
    stem=args.split.lower()+(f'_{output_tag}' if output_tag else '')
    dump_json(local/f'results_{stem}.json',{'split':args.split,'asr_backend':backend,'task_count':len(tasks),'method_count':len(methods),'presence_gate_seconds':GATE_SECONDS,'target_vad_threshold':tvad_threshold,'rows':rows})
    public=ROOT/'results/public/target_speaker_v1/stage7'; public.mkdir(parents=True,exist_ok=True)
    summary=summarize(rows)
    with (public/f'{stem}_metrics.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(summary[0]) if summary else ['method']);w.writeheader();w.writerows(summary)
    report={'version':'stage7_benchmark_v1','split':args.split,'asr_backend':backend,'task_count':len(tasks),'methods':list(methods),'presence_gate_seconds':GATE_SECONDS,'target_vad_threshold':tvad_threshold,'task_manifest_sha256':file_hash(local/'tasks.json'),'summary':summary,'public_rows_exclude_text':True}
    if backend=='whisper':
        whisper=__import__('deployment.whisper_engine',fromlist=['MODEL_ID','MODEL_REVISION'])
        report.update(asr_model=whisper.MODEL_ID,asr_model_revision=whisper.MODEL_REVISION)
    dump_json(public/f'{stem}_report.json',report)
    print(json.dumps(report,ensure_ascii=False,indent=2))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--split',required=True,choices=['Eval1','Eval2']);ap.add_argument('--max-tasks',type=int,default=0);ap.add_argument('--asr-backend',choices=['qwen','whisper'],default='qwen');ap.add_argument('--output-tag',default='');args=ap.parse_args();run(args)

