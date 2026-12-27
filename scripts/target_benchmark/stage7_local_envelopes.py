"""Compare local mixture additions with both DA microphones, with no ASR feedback."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.target_benchmark.stage7_nearfield_alignment_diagnostic import labels, envelope, HOP, RATE
from scripts.target_benchmark.stage7_replay_masks import counts_match, get_tasks
from scripts.target_benchmark.stage7_revision import (
    LOCAL, OUT, HARD, RAW, SETS, annotation_masks, group, load_json, nearfield_map, save, subsets,
)


def aligned_lag(far, near, solo):
    """Estimate lag from enrollment only. Positive lag indexes later DA frames."""
    ii = np.flatnonzero(solo)
    ii = ii[(ii>=4) & (ii<len(solo)-4)]
    if len(ii)<50 or np.std(far[ii])<1e-8:
        return 0
    candidates = [(float(np.corrcoef(far[ii],near[ii+d])[0,1]), -abs(d), d)
                  for d in range(-4,5) if np.std(near[ii+d])>1e-8]
    return max(candidates)[-1] if candidates else 0


def calibration(folder, channels):
    # All shifts are estimated before the 90 s evaluation boundary.
    frames = 90 * RATE // HOP
    def read(path):
        x, rate = sf.read(path,frames=frames*HOP,dtype='float32')
        assert rate==RATE and x.ndim==1 and len(x)==frames*HOP
        return envelope(x)
    far = read(folder/'DX01C01.wav')
    active = {}
    times = (np.arange(frames)+.5)*HOP/RATE
    for speaker, path in channels.items():
        active[speaker] = np.zeros(frames,bool)
        for iv in labels(path.with_suffix('.TextGrid')):
            if iv['speaker']==speaker and iv['start']<90:
                active[speaker] |= (times>=iv['start']) & (times<iv['end'])
    return {s:aligned_lag(far, read(path), active[s] & ~active[next(k for k in channels if k!=s)])
            for s,path in channels.items()}


def runs(mask, min_frames=20):
    frames = mask[:len(mask)//HOP*HOP].reshape(-1,HOP)
    on = frames.sum(axis=1) >= .9*HOP
    edges = np.flatnonzero(np.diff(np.r_[False,on,False])).reshape(-1,2)
    return [(int(a),int(b)) for a,b in edges if b-a>=min_frames]


def masked_power(wave, mask):
    x = wave.astype(float).reshape(-1,HOP)
    m = mask.reshape(-1,HOP)
    return np.log(np.sum(x*x*m, axis=1)/m.sum(axis=1)+1e-12)


def compare(far, a, b, mask):
    env = [masked_power(w,mask) for w in (far,a,b)]
    if min(np.std(x) for x in env)<1e-8:
        return None
    return np.corrcoef(env)[0,1:]


def composition(target, other, m):
    shares = [np.count_nonzero(m & x) / m.sum() for x in
              (target & ~other, other & ~target, target & other, ~(target | other))]
    return ['target','other','overlap','unlabelled'][np.argmax(shares)] if max(shares)>=.8 else 'mixed'


def segments(task, mask, channels, lags):
    raw, rate = sf.read(ROOT/task['audio'],dtype='float32')
    assert rate==RATE and len(mask)==len(raw) and not np.any(mask & (raw==0))
    target, other = annotation_masks(task,len(raw))
    origin = round(task['start']*RATE)
    names = [task['speaker'], task['registrations']['wrong_speaker']['speaker']]
    assert set(names)==set(channels)
    tracks = [sf.read(channels[s], start=origin-4*HOP, frames=len(raw)+8*HOP, dtype='float32')[0]
              for s in names]
    for a,b in runs(mask):
        lo, hi = a*HOP, b*HOP
        m = mask[lo:hi]
        cat = composition(target[lo:hi],other[lo:hi],m)
        for mode in ('zero','enrollment'):
            offsets = [(4+(lags[s] if mode=='enrollment' else 0))*HOP for s in names]
            parts = [w[lo+d:hi+d] for w,d in zip(tracks,offsets)]
            if any(len(y)!=len(m) for y in parts):
                continue
            result = compare(raw[lo:hi],*parts,m)
            if result is not None:
                yield dict(split=task['split'],session=task['session'],mode=mode,category=cat,
                           samples=int(m.sum()),target=result[0],other=result[1])


def summarize(rows):
    out = []
    rng = np.random.default_rng(2071)
    for split, ss in subsets(rows):
        for mode, mm in group(ss,'mode').items():
            for cat, sub in {'all':mm, **group(mm,'category')}.items():
                t = np.array([r['target'] for r in sub])
                o = np.array([r['other'] for r in sub])
                d = t-o
                sessions = group([dict(r,key=r['split']+'-'+r['session']) for r in sub],'key')
                ci = [None,None]
                if cat=='all':
                    sums = np.zeros((20000,2))
                    for _, sr in group(sub,'split').items():
                        v = np.array([[sum(r['target']-r['other'] for r in rr),len(rr)]
                                      for rr in group(sr,'session').values()])
                        sums += v[rng.integers(len(v),size=(20000,len(v)))].sum(axis=1)
                    ci = np.quantile(sums[:,0]/sums[:,1],[.025,.975])
                out.append(dict(split=split,lag=mode,annotation=cat,runs=len(sub),sessions=len(sessions),
                                seconds=sum(r['samples'] for r in sub)/RATE,
                                target_mean=t.mean(),competitor_mean=o.mean(),mean_difference=d.mean(),
                                low=ci[0],high=ci[1],target_higher=int(sum(d>0)),
                                competitor_higher=int(sum(d<0)),ties=int(sum(d==0))))
    return out


def main():
    tasks = list(get_tasks())
    if len(tasks)!=400 or any(prev['added_nonzero_samples'] and not p.exists() for _,prev,p in tasks):
        raise ValueError('Run stage7_replay_masks.py to completion first')
    by_split = {s:load_json(LOCAL / s.lower() / f'results_{s.lower()}.json')['rows'] for s in SETS}
    errors = {(r['source_id'],r['method']):r for rs in by_split.values() for r in rs
              if r['kind']=='conversation' and r['registration']=='same_session'}
    alignments, matched, changes, rows, all_rows, excluded = {}, [], [], [], [], []
    digest = hashlib.sha256()
    for task, prev, path in tasks:
        sid = task['source_id']
        n = prev['added_nonzero_samples']
        split = task['split']
        cat = 'no_addition'
        if n:
            with np.load(path) as obj:
                mask = obj['mask']
            matched_cells = counts_match(task,mask,prev)
            digest.update(np.packbits(mask).tobytes())
            folder = LOCAL/split.lower()/'audio'/task['session']
            if folder not in alignments:
                channels = nearfield_map(folder)
                alignments[folder] = channels, calibration(folder,channels)
            runs_for_task = list(segments(task,mask,*alignments[folder]))
            all_rows.extend(runs_for_task)
            if matched_cells:
                matched.append(n)
                rows.extend(runs_for_task)
            else:
                excluded.append(dict(split=split,archived_samples=n,replay_samples=int(mask.sum())))
            cat = 'mixed'
            for name in ('target_only','competitor_only','overlap','unannotated'):
                if prev[name+'_samples'] >= .8*n:
                    cat = name
        h, f = errors[sid,HARD], errors[sid,RAW]
        changes.append(dict(split=split, category=cat, chars=h['reference_units'],
                            **{k:f[k]-h[k] for k in ('errors','substitutions','deletions','insertions')}))
    if len(changes)!=400 or len(matched)+len(excluded)!=162:
        raise ValueError('Unexpected conversation or replay roster')
    save('local_envelopes',summarize(rows))
    save('local_envelopes_all_replays',summarize(all_rows))
    effects = []
    for split, ss in subsets(changes):
        for k, sub in group(ss,'category').items():
            effects.append(dict(split=split, category=k, tasks=len(sub),
                                **{x:sum(r[x] for r in sub) for x in ('chars','errors','substitutions','deletions','insertions')}))
    save('addition_window_edits',effects)
    meta = dict(conversations=len(changes),replayed=len(matched)+len(excluded),
                matching_tasks=len(matched),matching_added_samples=sum(matched),
                excluded_from_primary=excluded,
                concatenated_packbits_sha256=digest.hexdigest(),lag_channels=2*len(alignments),
                lag_ms=[int(v*10) for v in sorted(d for _,lags in alignments.values() for d in lags.values())],
                frame_ms=10,min_fraction=.9,min_consecutive_frames=20,annotation_purity=.8,
                bootstrap_draws=20000,seed=2071)
    (OUT/'replay.json').write_text(json.dumps(meta,indent=2)+'\n',encoding='utf-8')
    print(meta)


if __name__=='__main__':
    main()
