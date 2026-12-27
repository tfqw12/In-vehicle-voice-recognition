"""Prepare text-free local Eval1/Eval2 tasks under the frozen Stage 7 protocol."""
from __future__ import annotations
import argparse, hashlib, json, re, shutil, tarfile
from collections import defaultdict
from pathlib import Path
import sys
import numpy as np
import soundfile as sf
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.prepare_aishell5_car import parse_textgrid
from scripts.target_benchmark.protocol import canonical, conversation_windows, dump_json, evenly_select, file_hash, intersection_seconds
from scripts.target_benchmark.stage6_pilot import make_enrollment

MEM_RE=re.compile(r"^(?P<split>[^/]+)/(?P<session>[^/]+)/(?:\S+/)?(?P<name>DA\d+|DX\d+C\d+)\.(?P<ext>wav|TextGrid)$")

def read_labels(path):
    return [x for x in parse_textgrid(Path(path).read_text(encoding='utf-8-sig')) if canonical(x.get('text',''))]

def extract_session(archive, split, session, out):
    out.mkdir(parents=True,exist_ok=True)
    wanted={}
    with tarfile.open(archive,'r|gz') as tf:
        for m in tf:
            if not m.isfile(): continue
            ma=MEM_RE.match(m.name)
            if not ma or ma.group('split')!=split or ma.group('session')!=session: continue
            name=ma.group('name')+'.'+ma.group('ext')
            dest=out/name
            if dest.exists() and dest.stat().st_size==m.size:
                wanted[name]=dest; continue
            with tf.extractfile(m) as src, dest.open('wb') as dst:
                shutil.copyfileobj(src,dst)
            if dest.stat().st_size!=m.size: raise ValueError(f'truncated {m.name}')
            wanted[name]=dest
    if not any(k.startswith('DX01C01.') for k in wanted): raise ValueError(f'missing far field {split}/{session}')
    das=sorted(p for n,p in wanted.items() if n.startswith('DA') and n.endswith('.wav'))
    if not das: raise ValueError(f'missing near fields {split}/{session}')
    return wanted


def extract_sessions(archive, split, sessions, output):
    roots={sid:output/'audio'/sid for sid in sessions}
    for root in roots.values(): root.mkdir(parents=True,exist_ok=True)
    wanted=set(sessions)
    seen=set()
    with tarfile.open(archive,'r|gz') as tf:
        for m in tf:
            if not m.isfile(): continue
            ma=MEM_RE.match(m.name)
            if not ma or ma.group('split')!=split or ma.group('session') not in wanted: continue
            sid=ma.group('session'); name=ma.group('name')+'.'+ma.group('ext'); dest=roots[sid]/name
            if not (dest.exists() and dest.stat().st_size==m.size):
                with tf.extractfile(m) as src, dest.open('wb') as dst: shutil.copyfileobj(src,dst)
                if dest.stat().st_size!=m.size: raise ValueError(f'truncated {m.name}')
            seen.add((sid,name))
    for sid in sessions:
        if not any(name.startswith('DX01C01.') for ss,name in seen if ss==sid): raise ValueError(f'missing far field {split}/{sid}')
        if not any(name.startswith('DA') and name.endswith('.wav') for ss,name in seen if ss==sid): raise ValueError(f'missing near fields {split}/{sid}')
    return roots

def labels_for_session(folder):
    near={p.stem:read_labels(p.with_suffix('.TextGrid')) for p in sorted(folder.glob('DA*.wav'))}
    far=read_labels(folder/'DX01C01.TextGrid')
    speakers=sorted({x['speaker'] for rows in near.values() for x in rows})
    if not speakers: raise ValueError('no speakers')
    return near,far,speakers

def build_tasks(archive, split, session, output, reserve=90., enroll_seconds=1., windows_per_session=8, absent_per_target=2, pre_extracted=False, target_speakers=None, include_wrong_registration=True):
    session_dir=output/'audio'/session
    files={p.name:p for p in session_dir.iterdir()} if pre_extracted else extract_session(archive,split,session,session_dir)
    near,far,speakers=labels_for_session(session_dir)
    all_near=[x for rows in near.values() for x in rows]
    duration=min(sf.info(session_dir/'DX01C01.wav').duration, *(sf.info(p).duration for p in sorted(session_dir.glob('DA*.wav'))))
    usable_labels=[x for x in far if x['end']<=duration+1e-5]
    windows=evenly_select(conversation_windows(usable_labels,duration,reserve,20),windows_per_session)
    targets = speakers if target_speakers is None else list(target_speakers)
    if not targets or not set(targets).issubset(speakers):
        raise ValueError('Requested targets must occur in the session labels')
    enrollment_speakers = speakers if include_wrong_registration else targets
    enrollment={}
    for sp in enrollment_speakers:
        ch=next(ch for ch,rows in near.items() if any(x['speaker']==sp for x in rows))
        out=session_dir/f'enroll_{sp}_{int(enroll_seconds)}s.wav'
        enrollment[(session,sp)]=make_enrollment(all_near,sp,session_dir/(ch+'.wav'),reserve,enroll_seconds,out)
        enrollment[(session,sp)]['speaker']=sp
        enrollment[(session,sp)]['condition']='same_session'
    tasks=[]; excluded=[]
    for sp in targets:
        target_times=[(x['start'],x['end']) for x in all_near if x['speaker']==sp]
        absent_candidates=[x for x in sorted(usable_labels,key=lambda x:x['start']) if x['speaker']!=sp and x['start']>=reserve+.1 and .8<=x['end']-x['start']<=10 and intersection_seconds(target_times,x['start']-.1,x['end']+.1)==0]
        conditions=[('conversation',i,a,b) for i,(a,b) in enumerate(windows)]
        conditions += [('target_absent',i,x['start']-.05,x['end']+.05) for i,x in enumerate(evenly_select(absent_candidates,absent_per_target))]
        for kind,index,a,b in conditions:
            a=max(0.,round(a*16000)/16000); b=min(duration,round(b*16000)/16000)
            overlapping=[x for x in usable_labels if min(x['end'],b)-max(x['start'],a)>1e-5]
            if any(x['start']<a-1e-6 or x['end']>b+1e-6 for x in overlapping):
                excluded.append({'session':session,'speaker':sp,'kind':kind,'index':index,'reason':'truncated_annotation','start':a,'end':b}); continue
            ref=''.join(x['text'] for x in sorted(overlapping,key=lambda x:x['start']) if x['speaker']==sp)
            if kind=='target_absent' and canonical(ref):
                excluded.append({'session':session,'speaker':sp,'kind':kind,'index':index,'reason':'nonempty_absence_reference'}); continue
            raw=session_dir/f'{session}_{sp}_{kind}_{index:02d}.wav'
            wave,_=sf.read(session_dir/'DX01C01.wav',start=round(a*16000),stop=round(b*16000),dtype='float32')
            sf.write(raw,wave,16000,subtype='FLOAT')
            base=dict(source_id=f'{split.lower()}_{session}_{sp}_{kind}_{index:02d}',session=session,speaker=sp,kind=kind,index=index,split=split,subset='official_'+split.lower(),duration=len(wave)/16000,start=a,end=b,audio=str(raw.relative_to(ROOT).as_posix()),audio_sha256=file_hash(raw),reference=ref,competitor_reference=''.join(x['text'] for x in overlapping if x['speaker']!=sp),intervals=overlapping)
            # Add same-session and wrong-speaker registrations. The latter is
            # only a controlled error-registration condition and is never used
            # to calibrate thresholds.
            base['registrations']={
                'same_session':enrollment[(session,sp)],
            }
            if include_wrong_registration:
                base['registrations']['wrong_speaker'] = enrollment[(session,next(x for x in speakers if x!=sp))]
            tasks.append(base)
    return tasks,excluded,{'session':session,'speakers':speakers,'duration_seconds':duration,'window_candidates':len(windows),'enrollment':enrollment,'files':{k:file_hash(v) for k,v in files.items()}}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--archive',type=Path,required=True); ap.add_argument('--split',required=True,choices=['Eval1','Eval2']); ap.add_argument('--inventory',type=Path,required=True); ap.add_argument('--output',type=Path,default=None); ap.add_argument('--sessions',nargs='*'); a=ap.parse_args()
    inv=json.loads(a.inventory.read_text(encoding='utf-8'))
    selected=a.sessions or [x['session'] for x in inv['sessions'] if not x.get('dev_speaker_overlap') and x['speakers'] and all(sp.get('registration_1s_available') for sp in x['speaker_registration'])]
    output=a.output or ROOT/'results/local/target_speaker_v1/stage7'/a.split.lower()
    output.mkdir(parents=True,exist_ok=True)
    all_tasks=[]; all_excluded=[]; records=[]
    extract_sessions(a.archive,a.split,selected,output)
    for sid in selected:
        t,e,r=build_tasks(a.archive,a.split,sid,output,pre_extracted=True); all_tasks.extend(t); all_excluded.extend(e); records.append({k:v for k,v in r.items() if k not in ('enrollment','files')})
        print('prepared',a.split,sid,len(t),flush=True)
    dump_json(output/'tasks.json',all_tasks); dump_json(output/'excluded.json',all_excluded); dump_json(output/'sessions.json',records)
    public=ROOT/'results/public/target_speaker_v1/stage7'; public.mkdir(parents=True,exist_ok=True)
    dump_json(public/f'{a.split.lower()}_prepare_manifest.json',{'split':a.split,'archive_sha256':file_hash(a.archive),'session_count':len(records),'task_count':len(all_tasks),'excluded_count':len(all_excluded),'selected_sessions':selected,'protocol':'configs/target_speaker_stage7.json'})
    print(json.dumps({'split':a.split,'sessions':len(records),'tasks':len(all_tasks),'excluded':len(all_excluded)},ensure_ascii=False))
if __name__=='__main__': main()
