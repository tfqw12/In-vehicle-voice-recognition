"""Audit official AISHELL-5 Eval archives without publishing audio or transcripts.

The inventory is deliberately metadata-only. It streams TextGrid members from a
.tar.gz archive, computes registration availability under the frozen 90-second /
1-second protocol, and writes public tables containing counts and timing only.
"""
from __future__ import annotations
import argparse, hashlib, json, re, tarfile
from collections import defaultdict
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.prepare_aishell5_car import parse_textgrid
from scripts.target_benchmark.protocol import canonical, conversation_windows, intersection_seconds, merge_intervals

TEXTGRID_RE = re.compile(r"^(?P<split>[^/]+)/(?P<session>[^/]+)/(?:\S+/)?(?P<name>DA\d+|DX\d+C\d+)\.TextGrid$")

def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def labels_from_bytes(data):
    for enc in ('utf-8-sig','utf-8','gb18030','latin-1'):
        try:
            return parse_textgrid(data.decode(enc))
        except (UnicodeDecodeError, ValueError, IndexError):
            pass
    raise ValueError('unable to decode TextGrid')

def speech(rows):
    return [r for r in rows if canonical(r.get('text','')) and r['end'] > r['start']]

def speaker_stats(rows_by_channel, reserve=90.0):
    all_rows=[r for rows in rows_by_channel.values() for r in speech(rows)]
    speakers=sorted({r['speaker'] for r in all_rows})
    by_sp={s:sorted([r for r in all_rows if r['speaker']==s], key=lambda x:x['start']) for s in speakers}
    out=[]
    for s in speakers:
        others=[(r['start'],r['end']) for r in all_rows if r['speaker']!=s]
        eligible=[]
        for r in by_sp[s]:
            if r['end']>reserve or r['end']-r['start']<0.5:
                continue
            if intersection_seconds(others,max(0.,r['start']-.1),r['end']+.1)>0:
                continue
            eligible.append((r['start'],r['end']))
        cumulative=sum(b-a for a,b in eligible)
        def first_reach(goal):
            total=0.
            for a,b in eligible:
                take=min(b-a,goal-total)
                total += take
                if total >= goal-1e-9:
                    return a + take
            return None
        total_target=sum(max(0.,min(reserve,r['end'])-r['start']) for r in by_sp[s])
        short_count=sum(1 for r in by_sp[s] if r['end']-r['start']<1.0)
        out.append({
            'speaker':s,
            'target_label_seconds_0_90':round(total_target,6),
            'solo_seconds_0_90':round(cumulative,6),
            'first_1s_ready_seconds':None if first_reach(1.0) is None else round(first_reach(1.0),6),
            'first_6s_ready_seconds':None if first_reach(6.0) is None else round(first_reach(6.0),6),
            'registration_1s_available':cumulative>=1.0-1e-9,
            'registration_6s_available':cumulative>=6.0-1e-9,
            'utterance_count_0_90':len(by_sp[s]),
            'shorter_than_1s_fraction':round(short_count/max(1,len(by_sp[s])),6),
            'eligible_solo_interval_count_0_90':len(eligible),
            'minimum_eligible_interval_seconds':round(min((b-a for a,b in eligible),default=0.),6),
            'low_energy_target_fraction':None,
        })
    return out

def session_record(split, session, members, reserve=90.0):
    channels={k:v[0] for k,v in members.items() if k.startswith('DA')}
    if not channels:
        return None
    stats=speaker_stats(channels,reserve)
    all_rows=[r for rows in channels.values() for r in speech(rows)]
    duration=max([r['end'] for r in all_rows], default=0.)
    windows=conversation_windows(all_rows,duration,reserve,20) if duration>reserve else []
    return {
        'source_split':split, 'session':session,
        'nearfield_channels':sorted(channels),
        'speakers':sorted({x['speaker'] for x in stats}),
        'nearfield_label_end_seconds':round(duration,6),
        'conversation_window_candidates_after_90s':len(windows),
        'speakers_with_1s_registration':sum(x['registration_1s_available'] for x in stats),
        'speakers_with_6s_registration':sum(x['registration_6s_available'] for x in stats),
        'speaker_registration':stats,
        'textgrid_sha256':{k:v[1] for k,v in members.items()},
    }

def inspect_archive(archive, reserve=90.0):
    grouped=defaultdict(dict)
    member_count=0
    with tarfile.open(archive,'r|gz') as tf:
        for m in tf:
            if not m.isfile(): continue
            match=TEXTGRID_RE.match(m.name)
            if not match: continue
            f=tf.extractfile(m)
            if f is None: continue
            data=f.read()
            g=match.groupdict()
            grouped[(g['split'],g['session'])][g['name']] = (m.name,data,labels_from_bytes(data))
            member_count+=1
    sessions=[]
    for (split,session), members in sorted(grouped.items()):
        rec=session_record(split,session,{k:(v[2],hashlib.sha256(v[1]).hexdigest()) for k,v in members.items()},reserve)
        if rec:
            rec['member_count_textgrid']=len(members)
            sessions.append(rec)
    return sessions,member_count

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--archive',type=Path,required=True)
    ap.add_argument('--name',required=True,choices=['eval1','eval2','pilot'])
    ap.add_argument('--reserve-seconds',type=float,default=90.0)
    ap.add_argument('--output',type=Path,default=None)
    args=ap.parse_args()
    sessions,n=inspect_archive(args.archive,args.reserve_seconds)
    dev_path=ROOT/'data/target_speaker_benchmark_v1/examples.json'
    dev=set()
    if dev_path.exists():
        dev={x['target_speaker'] for x in json.loads(dev_path.read_text(encoding='utf-8'))}
    all_speakers={s for row in sessions for s in row['speakers']}
    for row in sessions:
        row['dev_speaker_overlap']=sorted(set(row['speakers']) & dev)
    summary={
        'version':'stage7_inventory_v1','archive_label':args.name,
        'archive_path':str(args.archive),'archive_bytes':args.archive.stat().st_size,
        'archive_sha256':sha256(args.archive),'textgrid_member_count':n,
        'session_count':len(sessions),'speaker_count':len(all_speakers),
        'dev_speaker_overlap':sorted(all_speakers & dev),
        'registration_protocol':{'reserve_seconds':args.reserve_seconds,'registration_seconds':[1.0,6.0],
            'eligible_speech':'non-empty target labels with annotated competing-speaker overlap removed'},
        'sessions':sessions,
    }
    out=args.output or (ROOT/'results/public/target_speaker_v1/stage7'/f'{args.name}_inventory.json')
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    # CSV-like compact table for analysis and spreadsheets.
    rows=[]
    for ses in sessions:
        for sp in ses['speaker_registration']:
            rows.append({'archive':args.name,'session':ses['session'],'speaker':sp['speaker'],**{k:v for k,v in sp.items() if k!='speaker'},'window_candidates':ses['conversation_window_candidates_after_90s']})
    csv=out.with_suffix('.csv')
    import csv as csvmod
    fields=list(rows[0]) if rows else ['archive','session','speaker']
    with csv.open('w',newline='',encoding='utf-8') as f:
        w=csvmod.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
    print(json.dumps({k:summary[k] for k in ('archive_label','archive_bytes','archive_sha256','textgrid_member_count','session_count','speaker_count','dev_speaker_overlap')},ensure_ascii=False,indent=2))

if __name__=='__main__': main()
