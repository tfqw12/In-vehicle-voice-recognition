"""Audit the annotated speaker-time composition of exact fallback-added samples.

This recomputes only the frozen hard-0.25 and raw-all-0.30 routing waveforms.
It does not decode ASR, select thresholds, or publish task identifiers/audio.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, sys, time
from pathlib import Path
import numpy as np
import soundfile as sf

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.target_benchmark.protocol import file_hash, load_json
from scripts.target_benchmark.frontends import LocalFrontends
from scripts.target_benchmark.stage5_raw import config as raw_config
from scripts.target_benchmark.stage7_benchmark import route_pair, patch_silero_jit_loader_for_windows_paths

BASE_PATH=ROOT/'configs/target_speaker_v1.json'
HARD_PATH=ROOT/'configs/target_speaker_stage4.json'
TASK_DIR=ROOT/'results/local/target_speaker_v1/stage7'
LOCAL_OUT=TASK_DIR/'added_sample_source_audit_local.json'
PUBLIC=ROOT/'results/public/target_speaker_v1/stage7'


def sha(path:Path)->str:
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def annotation_masks(task,n_samples,rate=16000):
    target=np.zeros(n_samples,dtype=bool)
    competitor=np.zeros(n_samples,dtype=bool)
    origin=float(task['start'])
    for iv in task.get('intervals',[]):
        lo=max(0,min(n_samples,int(round((float(iv['start'])-origin)*rate))))
        hi=max(0,min(n_samples,int(round((float(iv['end'])-origin)*rate))))
        if hi<=lo:continue
        (target if iv['speaker']==task['speaker'] else competitor)[lo:hi]=True
    return target,competitor


def count_composition(added,target,competitor):
    both=target&competitor
    cats={
        'target_only_samples':int(np.count_nonzero(added&target&~competitor)),
        'competitor_only_samples':int(np.count_nonzero(added&competitor&~target)),
        'overlap_samples':int(np.count_nonzero(added&both)),
        'unannotated_samples':int(np.count_nonzero(added&~(target|competitor))),
    }
    cats['added_nonzero_samples']=int(np.count_nonzero(added))
    if sum(cats[k] for k in ('target_only_samples','competitor_only_samples','overlap_samples','unannotated_samples'))!=cats['added_nonzero_samples']:
        raise ValueError('Sample categories do not partition the added waveform')
    return cats


def aggregate(rows):
    out={}
    cats=('target_only_samples','competitor_only_samples','overlap_samples','unannotated_samples','added_nonzero_samples')
    for split in ('Eval1','Eval2','Eval1+Eval2'):
        rr=rows if split=='Eval1+Eval2' else [r for r in rows if r['split']==split]
        if not rr:continue
        counts={k:sum(r[k] for r in rr) for k in cats}
        total=counts['added_nonzero_samples']
        out[split]={
            'conversation_tasks':len(rr),
            'added_nonzero_samples':total,
            'added_seconds':total/16000,
            'target_only_seconds':counts['target_only_samples']/16000,
            'competitor_only_seconds':counts['competitor_only_samples']/16000,
            'overlap_seconds':counts['overlap_samples']/16000,
            'unannotated_seconds':counts['unannotated_samples']/16000,
            'target_only_percent_of_added':100*counts['target_only_samples']/total if total else None,
            'competitor_only_percent_of_added':100*counts['competitor_only_samples']/total if total else None,
            'overlap_percent_of_added':100*counts['overlap_samples']/total if total else None,
            'unannotated_percent_of_added':100*counts['unannotated_samples']/total if total else None,
            'task_count_with_added_samples':sum(r['added_nonzero_samples']>0 for r in rr),
        }
    return out


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--limit',type=int,default=0,help='Process at most this many pending tasks. Zero means all.')
    ap.add_argument('--aggregate-only',action='store_true',help='Validate complete local route rows and publish aggregate files without rerouting.')
    args=ap.parse_args()
    saved=load_json(LOCAL_OUT) if LOCAL_OUT.exists() else None
    if args.aggregate_only:
        if not saved or len(saved.get('rows',[])) != 400:
            raise ValueError('Aggregate-only requires the complete 400-task local audit')
        expected=[]
        for split in ('Eval1','Eval2'):
            for task in load_json(TASK_DIR/split.lower()/'tasks.json'):
                if task['kind']=='conversation': expected.append(f"{split}:{task['source_id']}")
        actual=[r['task_key'] for r in saved['rows']]
        if set(expected)!=set(actual) or len(actual)!=len(set(actual)):
            raise ValueError('Local audit roster does not match frozen conversation tasks')
        for r in saved['rows']:
            if sum(r[k] for k in ('target_only_samples','competitor_only_samples','overlap_samples','unannotated_samples')) != r['added_nonzero_samples']:
                raise ValueError('Added-sample categories do not partition samples')
        rows=saved['rows']; signature=saved['signature']; summary=aggregate(rows)
        PUBLIC.mkdir(parents=True,exist_ok=True)
        csv_path=PUBLIC/'fallback_added_sample_source_summary.csv'
        fields=['split','conversation_tasks','task_count_with_added_samples','added_nonzero_samples','added_seconds','target_only_seconds','competitor_only_seconds','overlap_seconds','unannotated_seconds','target_only_percent_of_added','competitor_only_percent_of_added','overlap_percent_of_added','unannotated_percent_of_added']
        with csv_path.open('w',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=fields); writer.writeheader()
            for split,v in summary.items(): writer.writerow({'split':split,**v})
        result={'analysis':'Annotation-time composition of exact nonzero samples added by the frozen raw-all-0.30 route over the hard-0.25 parent.',
            'population':'Same-session registration, target-present conversation tasks from eligible Eval1 and Eval2 sessions.',
            'counting':'An added sample is a sample where the hard parent is exactly zero and the fallback waveform is nonzero. Categories use target and competitor annotation intervals relative to the original window. Overlap and unannotated samples are kept separate.',
            'interpretation_limit':'Speaker labels describe annotation-time occupancy. A mono mixture sample during target-only or competitor-only annotation does not measure that speaker’s acoustic energy. Overlap samples cannot be assigned to one speaker. No character-level attribution is made.',
            'tasks':len(rows),'gpu':'NVIDIA GeForce RTX 4060 Ti','source_signature':signature,
            'input_sha256':{'Eval1_tasks':sha(TASK_DIR/'eval1'/'tasks.json'),'Eval2_tasks':sha(TASK_DIR/'eval2'/'tasks.json')},
            'summary':summary,'csv':csv_path.name,
            'memory_note':'Peak reserved values accumulated caching-allocator reservations across requests, so they are omitted as per-request peaks. Peak allocated values are retained only in the local audit file.'}
        (PUBLIC/'fallback_added_sample_source_summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)
        return
    import torch
    if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable. This audit requires the configured GPU route.')
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    base=load_json(BASE_PATH); c=raw_config(); hardc=load_json(HARD_PATH)
    signature=hashlib.sha256((sha(BASE_PATH)+sha(HARD_PATH)+sha(Path(__file__))).encode()).hexdigest()
    tasks=[]
    for split in ('Eval1','Eval2'):
        for task in load_json(TASK_DIR/split.lower()/'tasks.json'):
            if task['kind']=='conversation':
                tasks.append((split,task))
    rows=[]
    if LOCAL_OUT.exists():
        saved=load_json(LOCAL_OUT)
        if saved.get('signature')!=signature:raise ValueError('Resume file signature does not match the frozen route.')
        rows=saved.get('rows',[])
    done={r['task_key'] for r in rows}
    pending=[(split,t) for split,t in tasks if f"{split}:{t['source_id']}" not in done]
    if args.limit:pending=pending[:args.limit]
    patch_silero_jit_loader_for_windows_paths()
    frontend=LocalFrontends(base)
    started=time.perf_counter()
    for idx,(split,task) in enumerate(pending,1):
        enroll=task['registrations']['same_session']
        if enroll['speaker']!=task['speaker']:raise ValueError('Same-session enrollment identity mismatch')
        raw=sf.read(ROOT/task['audio'],dtype='float32')[0]
        torch.cuda.reset_peak_memory_stats()
        hard,fallback,_=route_pair(frontend,raw,ROOT/enroll['audio'],c,hardc)
        if hard.shape!=fallback.shape or hard.shape!=raw.shape:raise ValueError('Route waveform length mismatch')
        if not np.array_equal(hard[hard!=0],fallback[hard!=0]):raise ValueError('Fallback changed nonzero parent samples')
        added=(hard==0)&(fallback!=0)
        target,competitor=annotation_masks(task,len(raw))
        row={'task_key':f"{split}:{task['source_id']}",'split':split,**count_composition(added,target,competitor),
             'route_seconds':len(raw)/16000,'peak_allocated_mib':torch.cuda.max_memory_allocated()/2**20,
             'peak_reserved_mib':torch.cuda.max_memory_reserved()/2**20}
        rows.append(row)
        LOCAL_OUT.write_text(json.dumps({'signature':signature,'rows':rows},ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        if idx%5==0 or idx==len(pending):
            print(f"routed {idx}/{len(pending)} pending, total {len(rows)}/{len(tasks)}, elapsed {time.perf_counter()-started:.1f}s, peak alloc {row['peak_allocated_mib']:.0f} MiB",flush=True)
    complete=len(rows)==len(tasks)
    summary=aggregate(rows)
    if complete:
        PUBLIC.mkdir(parents=True,exist_ok=True)
        csv_path=PUBLIC/'fallback_added_sample_source_summary.csv'
        fields=['split','conversation_tasks','task_count_with_added_samples','added_seconds','target_only_seconds','competitor_only_seconds','overlap_seconds','unannotated_seconds','target_only_percent_of_added','competitor_only_percent_of_added','overlap_percent_of_added','unannotated_percent_of_added']
        with csv_path.open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
            for split,v in summary.items():w.writerow({'split':split,**v})
        result={'analysis':'Annotation-time composition of exact nonzero samples added by the frozen raw-all-0.30 route over the hard-0.25 parent.',
            'population':'Same-session registration, target-present conversation tasks from eligible Eval1 and Eval2 sessions.',
            'counting':'An added sample is a sample where the hard parent is exactly zero and the fallback waveform is nonzero. Categories use target and competitor annotation intervals relative to the original window. Overlap and unannotated samples are kept separate.',
            'interpretation_limit':'Speaker labels describe annotation-time occupancy. A mono mixture sample during target-only or competitor-only annotation does not measure that speaker’s acoustic energy. Overlap samples cannot be assigned to one speaker. No character-level attribution is made.',
            'tasks':len(rows),'gpu':torch.cuda.get_device_name(0),'source_signature':signature,
            'input_sha256':{'Eval1_tasks':sha(TASK_DIR/'eval1'/'tasks.json'),'Eval2_tasks':sha(TASK_DIR/'eval2'/'tasks.json')},
            'summary':summary,'csv':csv_path.name,'wall_seconds':time.perf_counter()-started,
            'peak_allocated_mib':max(r['peak_allocated_mib'] for r in rows),
            'peak_reserved_mib':max(r['peak_reserved_mib'] for r in rows)}
        (PUBLIC/'fallback_added_sample_source_summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)
    else:
        print(json.dumps({'complete':False,'completed_tasks':len(rows),'expected_tasks':len(tasks),'summary':summary},ensure_ascii=False),flush=True)

if __name__=='__main__':main()
