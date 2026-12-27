"""Score frozen speaker-similarity threshold on speaker-labelled external chunks.

This post-hoc diagnostic uses no ASR text and does not tune or change the
0.30 routing threshold. It reports aggregate statistics only in the public file.
"""
from __future__ import annotations
import csv, hashlib, json, math, subprocess, time
from pathlib import Path
import numpy as np
import soundfile as sf
ROOT=Path(__file__).resolve().parents[2]
LOCAL=ROOT/'results/local/target_speaker_v1/stage7'
PUBLIC=ROOT/'results/public/target_speaker_v1/stage7'
THRESHOLD=.30
MIN_LABEL_COVERAGE=.50
PURE_SHARE=.80
MAX_OVERLAP_SHARE=.10
MIN_OVERLAP_SHARE=.10
BOOT=20_000
SEED=20261228
RATE=16000


def intervals_state(intervals, registered, a, b):
    other=sorted({x['speaker'] for x in intervals if x['speaker']!=registered})
    bounds={float(a),float(b)}
    for x in intervals:
        lo=max(a,float(x['start']));hi=min(b,float(x['end']))
        if hi>lo: bounds.add(lo);bounds.add(hi)
    bounds=sorted(bounds)
    reg=oth=ov=none=0.0
    for lo,hi in zip(bounds,bounds[1:]):
        mid=(lo+hi)/2
        active={x['speaker'] for x in intervals if x['start']<=mid<x['end']}
        dt=hi-lo
        if registered in active and active.intersection(other): ov+=dt
        elif registered in active: reg+=dt
        elif active.intersection(other): oth+=dt
        else: none+=dt
    return reg,oth,ov,none


def row_class(intervals,registered,a,b):
    reg,oth,ov,none=intervals_state(intervals,registered,a,b)
    labelled=reg+oth+ov
    coverage=labelled/max(b-a,1e-9)
    if coverage<MIN_LABEL_COVERAGE or labelled<=0: label='ambiguous'
    elif ov/labelled>=MIN_OVERLAP_SHARE: label='overlap'
    elif reg/labelled>=PURE_SHARE and ov/labelled<=MAX_OVERLAP_SHARE: label='same'
    elif oth/labelled>=PURE_SHARE and ov/labelled<=MAX_OVERLAP_SHARE: label='different'
    else: label='ambiguous'
    return label,{'registered_only_seconds':reg,'other_only_seconds':oth,'overlap_seconds':ov,'unlabelled_seconds':none,
                  'labelled_coverage':coverage,'overlap_fraction_of_labelled':ov/labelled if labelled else 0.0}


def calc_stats(records):
    from sklearn.metrics import roc_auc_score,roc_curve
    pos=[r for r in records if r['label']=='same'];neg=[r for r in records if r['label']=='different']
    out={'same_chunks':len(pos),'different_chunks':len(neg),'ambiguous_chunks':sum(r['label']=='ambiguous' for r in records),
         'overlap_chunks':sum(r['label']=='overlap' for r in records)}
    if pos and neg:
        scores=np.asarray([r['score'] for r in pos+neg],float)
        y=np.asarray([1]*len(pos)+[0]*len(neg),int)
        auc=float(roc_auc_score(y,scores));fpr,tpr,th=roc_curve(y,scores,drop_intermediate=False)
        fnr=1-tpr;ix=int(np.nanargmin(np.abs(fpr-fnr)))
        out.update({'auroc':auc,'eer_percent':100*float((fpr[ix]+fnr[ix])/2),'eer_threshold':float(th[ix]),
                    'far_at_0_30_percent':100*sum(r['score']>=THRESHOLD for r in neg)/len(neg),
                    'frr_at_0_30_percent':100*sum(r['score']<THRESHOLD for r in pos)/len(pos),
                    'same_accept_at_0_30_percent':100*sum(r['score']>=THRESHOLD for r in pos)/len(pos),
                    'different_reject_at_0_30_percent':100*sum(r['score']<THRESHOLD for r in neg)/len(neg)})
    overlap=[r for r in records if r['label']=='overlap']
    out['overlap_accept_at_0_30_percent']=100*sum(r['score']>=THRESHOLD for r in overlap)/len(overlap) if overlap else None
    out['overlap_chunks_under_1s']=sum(r['label']=='overlap' and r['duration']<1 for r in records)
    out['overlap_accept_under_1s_percent']=100*sum(r['label']=='overlap' and r['duration']<1 and r['score']>=THRESHOLD for r in records)/out['overlap_chunks_under_1s'] if out['overlap_chunks_under_1s'] else None
    return out


def bootstrap(records,metric,seed):
    # Session-cluster percentile interval for FAR/FRR, preserving every crop
    # from a sampled session. The positive and negative class denominators vary.
    sessions=sorted({r['session'] for r in records})
    if not sessions: return None
    by={s:[r for r in records if r['session']==s] for s in sessions}
    rng=np.random.default_rng(seed); vals=[]
    for _ in range(BOOT):
        draw=rng.choice(sessions,size=len(sessions),replace=True)
        chosen=[r for s in draw for r in by[s]]
        pos=[r for r in chosen if r['label']=='same'];neg=[r for r in chosen if r['label']=='different']
        denom=len(pos) if metric=='frr' else len(neg)
        if denom:
            numer=sum((r['score']<THRESHOLD) if metric=='frr' else (r['score']>=THRESHOLD) for r in (pos if metric=='frr' else neg))
            vals.append(100*numer/denom)
    return [float(x) for x in np.quantile(vals,[.025,.975])] if vals else None


def main():
    import torch
    import sys
    sys.path.insert(0,str(ROOT))
    from scripts.target_benchmark.frontends import LocalFrontends
    from scripts.target_benchmark.stage5 import split_islands,crop_span
    from scripts.target_benchmark.stage7_benchmark import patch_silero_jit_loader_for_windows_paths
    if not torch.cuda.is_available(): raise RuntimeError('CUDA is required for the frozen WeSep speaker encoder')
    patch_silero_jit_loader_for_windows_paths()
    base=json.loads((ROOT/'configs/target_speaker_v1.json').read_text(encoding='utf-8'))
    frontend=LocalFrontends(base)
    all_records=[];resource=[];start_all=time.perf_counter();tasks_seen=0
    for split in ('eval1','eval2'):
        taskpath=LOCAL/split/'tasks.json';tasks=json.loads(taskpath.read_text(encoding='utf-8'))
        for task in tasks:
            wave,rate=sf.read(ROOT/task['audio'],dtype='float32')
            if rate!=RATE or wave.ndim!=1: raise ValueError(f'Unexpected audio for {task["source_id"]}')
            feat,_=frontend.features(wave,use_cache=True,representation='frame')
            islands=split_islands(feat['vad'],3.0)
            enrolls={name:frontend.enrollment(ROOT/info['audio']) for name,info in task['registrations'].items()}
            speakers={name:info['speaker'] for name,info in task['registrations'].items()}
            for a,b,whole in islands:
                lo,hi=crop_span(a,b,len(wave)/RATE,.4)
                emb=frontend.embedding(wave[round(lo*RATE):round(hi*RATE)])
                valid=bool(np.linalg.norm(emb)>.1)
                for condition,enroll in enrolls.items():
                    registered=speakers[condition]
                    score=float(emb@enroll) if valid else 0.0
                    local_intervals=[dict(speaker=x['speaker'],start=float(x['start'])-float(task['start']),end=float(x['end'])-float(task['start'])) for x in task.get('intervals',[])]
                    label,parts=row_class(local_intervals,registered,lo,hi)
                    all_records.append({'split':split,'session':task['session'],'source_id':task['source_id'],
                        'registration_condition':condition,'kind':task['kind'],'label':label,'score':score,
                        'duration':float(hi-lo),'island_seconds':float(whole),'embedding_valid':valid,
                        **parts})
            tasks_seen+=1
            if tasks_seen%25==0:
                torch.cuda.synchronize();resource.append({'tasks':tasks_seen,'allocated_gib':float(torch.cuda.max_memory_allocated()/2**30),
                    'reserved_gib':float(torch.cuda.max_memory_reserved()/2**30),'elapsed_seconds':time.perf_counter()-start_all})
                print(f"scored {tasks_seen}/{sum(len(json.loads((LOCAL/s/'tasks.json').read_text(encoding='utf-8'))) for s in ('eval1','eval2'))} tasks; CUDA allocated peak {resource[-1]['allocated_gib']:.2f} GiB",flush=True)
    localout=LOCAL/'raw_cosine_external_segment_scores.json'
    raw={'analysis':'external raw-mixture ECAPA cosine transfer audit','threshold_frozen':THRESHOLD,
         'label_rule':{'minimum_annotation_coverage':MIN_LABEL_COVERAGE,'pure_speaker_share':PURE_SHARE,
                       'maximum_overlap_share_for_clean_class':MAX_OVERLAP_SHARE,'overlap_minimum_share':MIN_OVERLAP_SHARE},
         'records':all_records,'resource_samples':resource,'tasks':tasks_seen,
         'input_sha256':{s:hashlib.sha256((LOCAL/s/'tasks.json').read_bytes()).hexdigest() for s in ('eval1','eval2')}}
    localout.write_text(json.dumps(raw,indent=2)+'\n',encoding='utf-8')
    summaries=[]
    for split in ('eval1','eval2','Eval1+Eval2'):
        for condition in ('same_session','wrong_speaker','both'):
            rr=[r for r in all_records if (split=='Eval1+Eval2' or r['split']==split) and
                (condition=='both' or r['registration_condition']==condition)]
            for stratum,subset in [('all',rr),('under_1s',[r for r in rr if r['duration']<1]),
                                   ('at_least_1s',[r for r in rr if r['duration']>=1])]:
                sm=calc_stats(subset)
                if sm.get('same_chunks') and sm.get('different_chunks'):
                    sm['far_session_bootstrap_95']=bootstrap(subset,'far',SEED+len(summaries)*2)
                    sm['frr_session_bootstrap_95']=bootstrap(subset,'frr',SEED+len(summaries)*2+1)
                summaries.append({'split':split,'registration_condition':condition,'stratum':stratum,**sm})
    public={'analysis':'post-hoc transfer of the frozen ECAPA cosine cutoff to unseen Eval1 and Eval2 speaker pairs',
            'threshold':THRESHOLD,'threshold_changed':False,'enrollment_duration_seconds':1.0,
            'positive_class':'accepted raw-VAD island is predominantly annotated speech from the enrolled speaker',
            'negative_class':'accepted raw-VAD island is predominantly annotated speech from the other speaker',
            'overlap_class':'annotated speech from both occupants occupies the declared share; reported separately from FAR/FRR',
            'ambiguous_islands_excluded_from_roc':True,'records_include_task_ids':False,
            'confidence_intervals':'20,000 session-cluster bootstrap replicates, percentile 95% intervals for FAR and FRR',
            'summary':summaries,'task_counts':{'eval1':len(json.loads((LOCAL/'eval1/tasks.json').read_text(encoding='utf-8'))),
                                               'eval2':len(json.loads((LOCAL/'eval2/tasks.json').read_text(encoding='utf-8')))},
            'public_aggregate_contains_no_audio_text_or_speaker_ids':True,
            'input_sha256':raw['input_sha256'],'local_diagnostic_file':str(localout.relative_to(ROOT))}
    PUBLIC.mkdir(parents=True,exist_ok=True)
    (PUBLIC/'raw_cosine_external_transfer.json').write_text(json.dumps(public,indent=2)+'\n',encoding='utf-8')
    with (PUBLIC/'raw_cosine_external_transfer.csv').open('w',newline='',encoding='utf-8') as f:
        keys=list(summaries[0]);w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(summaries)
    print(json.dumps(summaries,indent=2),flush=True)

if __name__=='__main__':main()
