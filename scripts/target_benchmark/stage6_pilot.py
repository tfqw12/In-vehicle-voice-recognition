"""Independent AISHELL-5 Eval1 pilot on ELDA archive 1807925818 bytes, session 001."""
from collections import Counter
import gc
from pathlib import Path
import tarfile
import numpy as np
import soundfile as sf
from scripts.evaluate import edit_counts
from scripts.target_benchmark.prepare import (read_labels, make_enrollment, intersection_seconds,
    conversation_windows, evenly_select)
from scripts.target_benchmark.stage6 import (ROOT, load_json, dump_json, file_hash, paths, settings,
    make_task, decode, canonical, summarize)
from scripts.target_benchmark.stage5_timing import route, LocalFrontends, config


def envelope(w):
    n = len(w)//320
    p = np.mean(w[:n*320].reshape(n,320).astype(float)**2,axis=1)
    return np.log10(p+1e-10)


def prepare(archive,base,local,public,short=False):
    names = {ch+'.'+kind for ch in ['DA03','DA04','DX01C01'] for kind in ['TextGrid','wav']}
    folder = local/'001'
    folder.mkdir(exist_ok=True)
    with tarfile.open(archive,'r|gz') as f:
        for m in f:
            if not m.isfile():
                continue
            if not m.name.startswith('Eval1/001/'):
                raise ValueError('Wrong mirror version or missing pilot tracks')
            name = Path(m.name).name
            if name in names and 0<m.size<32000000:
                data = f.extractfile(m).read()
                if len(data)!=m.size:
                    raise ValueError('Truncated pilot track')
                (folder/name).write_bytes(data)
                names.remove(name)
            if not names:
                break
    if names:
        raise ValueError('Missing tracks')
    hashes={p.name:file_hash(p) for p in folder.iterdir()}
    old = ROOT/base['data_dir']
    dev_wav=list((old/'raw').glob('*/*.wav'))
    if not dev_wav or set(hashes.values()) & {file_hash(p) for p in dev_wav}:
        raise ValueError('Dev inventory unavailable or matching recordings')
    dev={e['target_speaker'] for e in load_json(old/'examples.json')}
    labels=read_labels(folder/'DX01C01.TextGrid')
    near=[]
    channels={}
    for ch in ['DA03','DA04']:
        rr=read_labels(folder/(ch+'.TextGrid'))
        sp,={r['speaker'] for r in rr}
        channels[sp]=ch
        near+=rr
    def key(r):
        return r['speaker'],round(r['start'],3),round(r['end'],3),r['text']
    if len(channels)!=2 or dev.intersection(channels) or Counter(map(key,near))!=Counter(map(key,labels)):
        raise ValueError('Dev overlap or annotation mismatch')
    signals={}
    for ch in ['DA03','DA04','DX01C01']:
        w,rate=sf.read(folder/(ch+'.wav'),dtype='float32')
        if w.ndim!=1 or rate!=16000 or len(w)/rate<max(x['end'] for x in labels):
            raise ValueError('Invalid track')
        signals[ch]=w
    raw=signals['DX01C01']
    end=min(map(len,signals.values()))/16000
    n=int(50*max(x['end'] for x in labels))
    x=envelope(raw)[:n]
    y=envelope(signals['DA03'][:int(end*16000)]+signals['DA04'][:int(end*16000)])[:n]
    corr=[float(np.corrcoef(x[100:-100],y[100+i:n-100+i])[0,1]) for i in range(-100,101)]
    lag=int(np.argmax(corr))-100
    audit=dict(mirror='https://openslr.elda.org/resources/159/Eval1.tar.gz',archive_bytes=1807925818,
        session='001',track_sha256=hashes,matched_labels=len(labels),speaker_channels=channels,
        dev_speaker_overlap=0,dev_wav_compared=len(dev_wav),dev_file_matches=0,
        durations={ch:len(w)/rate for ch,w in signals.items()},last_label_end=max(x['end'] for x in labels),
        envelope_zero_lag=corr[100],peak_lag_ms=lag*20,peak_corr=max(corr),common_end=end)
    dump_json(public/'audit.json',audit)
    print(audit,flush=True)
    if abs(lag)>5 or not np.isfinite(corr).all() or max(corr)<.1:
        raise ValueError('Inspect timing before scoring')
    seconds=1 if short else 6
    if short:
        original=load_json(ROOT/settings('pilot')['public_dir']/'windows.json')
        end=min(w['start'] for w in original)
        labels=[r for r in labels if r['end']<=end]
    reserve=90.
    for sp in channels:
        other=[(x['start'],x['end']) for x in labels if x['speaker']!=sp]
        total=0.
        for r in sorted(labels,key=lambda t:t['start']):
            a,b=r['start'],r['end']
            if r['speaker']==sp and b-a>=.5 and not intersection_seconds(other,max(0,a-.1),b+.1):
                total+=b-a
                if total>=seconds:
                    reserve=max(reserve,b+.2)
                    break
        else:
            raise ValueError('Insufficient enrollment')
    if short and reserve!=90.:
        raise ValueError('Insufficient initial enrollment')
    audit.update(reserve_seconds=reserve,enrollment_seconds=seconds,window_limit=end)
    dump_json(public/'audit.json',audit)
    windows=evenly_select(conversation_windows(labels,end,reserve,20),8)
    jobs=[]
    skipped=[]
    for sp,ch in sorted(channels.items()):
        path=local/(sp+'.wav')
        enroll=make_enrollment(labels,sp,folder/(ch+'.wav'),reserve,seconds,path)
        if abs(enroll['seconds']-seconds)>.001:
            raise ValueError('Short enrollment')
        target=[(x['start'],x['end']) for x in labels if x['speaker']==sp]
        absent=[(r['start']-.05,r['end']+.05) for r in sorted(labels,key=lambda t:t['start']) if r['speaker']!=sp
                and r['start']>=reserve+.1 and .8<=r['end']-r['start']<=10
                and not intersection_seconds(target,r['start']-.1,r['end']+.1)]
        for kind,items in [('conversation',windows),('target_absent',evenly_select(absent,2))]:
            for i,(a,b) in enumerate(items):
                a,b=round(a*rate)/rate,round(b*rate)/rate
                rows=[r for r in labels if min(b,r['end'])-max(a,r['start'])>1e-5]
                if a<reserve or b>end+1e-5 or any(r['start']<a-1e-6 or r['end']>b+1e-6 for r in rows):
                    if short:
                        skipped.append(dict(kind=kind,start=a,end=b,speaker=sp))
                        continue
                    raise ValueError('Truncated reference')
                ref=canonical(''.join(r['text'] for r in sorted(rows,key=lambda t:t['start']) if r['speaker']==sp))
                if kind=='target_absent' and ref:
                    raise ValueError('Invalid absence')
                job=dict(source_id=f'eval1_001_{sp}_{kind}_{i}',session='001',speaker=sp,kind=kind,
                    registration='same_session',split='official_eval1_pilot',subset='pilot',duration=b-a,start=a,end=b)
                jobs.append((job,raw[round(a*rate):round(b*rate)],path,ref))
    dump_json(public/'excluded.json',skipped)
    dump_json(public/'windows.json',[j[0] for j in jobs])
    return jobs


def main():
    import sys
    short='--short' in sys.argv
    study=settings('sensitivity' if short else 'pilot')
    base,local,public=paths(study)
    jobs=prepare(Path(sys.argv[1]),base,local,public,short)
    if '--audit-only' in sys.argv:
        return
    import torch
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    frontend=LocalFrontends(base)
    c=config()
    control=load_json(ROOT/c['control_config'])
    tasks=[]
    refs={}
    for job,wave,enroll,ref in jobs:
        for name in ['hard_025','raw_all_03']:
            out,_=route(frontend,wave,enroll,name,.1,c,control)
            if name=='hard_025':
                hard=out
            elif np.any((hard!=0)&(out!=hard)):
                raise ValueError('Parent changed across runs')
            t=make_task(local,job,name,out)
            refs[t['id']]=ref
            tasks.append(t)
        print('Prepared',len(tasks),flush=True)
    del frontend
    gc.collect()
    torch.cuda.empty_cache()
    pred=decode(study,tasks)
    rows=[]
    for t in tasks:
        hyp=canonical(pred[t['id']])
        rows.append(dict(source_id=t['source_id'],method=t['method'],kind=t['kind'],hypothesis_units=len(hyp),
                         **edit_counts(refs[t['id']],hyp)))
    result=summarize(rows)
    dump_json(public/'results.json',dict(summary=result,rows=rows))
    print(result)


if __name__=='__main__':
    main()
