"""Post-hoc full-pair diagnostics. No fitting or ASR decoding. Run from repo root."""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.target_benchmark.frontends import LocalFrontends
from scripts.target_benchmark.protocol import file_hash, load_json
from scripts.target_benchmark.stage5 import crop_span, split_islands
from scripts.target_benchmark.stage7_added_sample_source_audit import annotation_masks
from scripts.target_benchmark.stage7_benchmark import patch_silero_jit_loader_for_windows_paths
from scripts.target_benchmark.stage7_gate_strata_audit import nearfield_map

LOCAL = ROOT / 'results/local/target_speaker_v1/stage7'
PUBLIC = ROOT / 'results/public/target_speaker_v1/stage7'
OUT = PUBLIC / 'revision'
SETS = ('Eval1', 'Eval2')
REGS = ('same_session', 'wrong_speaker')
HARD, RAW, GATE = ('hard_025', 'raw_all_03', 'raw_all_03_presence_gate')
SEED, DRAWS = 12701, 50000


def save(name, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / (name + '.csv')).open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def group(rows, field):
    result = defaultdict(list)
    for r in rows:
        result[r[field]].append(r)
    return dict(sorted(result.items()))


def subsets(rows):
    return {**group(rows, 'split'), 'Pooled': rows}.items()


def rms_db(x):
    return float(10 * np.log10(1e-12 + np.mean(x.astype(float) ** 2))) if x.size else None


def read_inputs():
    scores_path = LOCAL / 'raw_cosine_external_segment_scores.json'
    by_task = group(load_json(scores_path)['records'], 'source_id')
    patch_silero_jit_loader_for_windows_paths()
    front = LocalFrontends(load_json(ROOT/'configs/target_speaker_v1.json'), device='cpu')
    rows, scores = [], []
    inputs = [scores_path]
    for split in SETS:
        base = LOCAL / split.lower()
        inputs.extend([base / 'tasks.json', base / f'results_{split.lower()}.json'])
        tasks = load_json(inputs[-2])
        raw_rows = load_json(inputs[-1])['rows']
        data = {(r['source_id'], r['registration'], r['method']): r for r in raw_rows}
        assert len(data) == len(raw_rows) == 6 * len(tasks)
        pair_ids = {}
        for i, (session, items) in enumerate(group(tasks, 'session').items(), 1):
            participants = tuple(sorted({t['speaker'] for t in items}))
            assert len(participants) == 2
            pair = pair_ids.setdefault(participants, f'{split}-P{len(pair_ids)+1}')
            near = nearfield_map(base/'audio'/session)
            for t in items:
                sid = t['source_id']
                x, rate = sf.read(ROOT / t['audio'], dtype='float32')
                assert rate == 16000 and file_hash(ROOT/t['audio']) == t['audio_sha256']
                target, other = annotation_masks(t, len(x))
                start = round(rate*t['start'])
                z = sf.read(near[t['speaker']], start=start, frames=len(x), dtype='float32')[0]
                if t['kind'] == 'target_absent':
                    assert not target.any() and other.any()
                features, _ = front.features(x, representation='frame')
                vad = features['vad']
                row = dict(split=split, session=f'{split}-{i:02d}', pair=pair, window=t['index'],
                           kind=t['kind'], energy=rms_db(x), vad=sum(b-a for a,b in vad),
                           other_sec=other.sum()/rate, target_sec=target.sum()/rate,
                           target_db=rms_db(z[target]), overlap=bool((target & other).any()))
                for reg in REGS:
                    h, f, g = [data[sid,reg,m] for m in (HARD, RAW, GATE)]
                    assert h['reference_units'] == f['reference_units'] == g['reference_units']
                    assert g['output_suppressed'] == (f['activity_seconds'] < .1)
                    rows.append(dict(row, registration=reg, n=f['reference_units'], h=h['errors'],
                                     f=f['errors'], delta=f['errors']-h['errors'], g=g['errors'],
                                     fu=f['hypothesis_units'], gu=g['hypothesis_units'],
                                     activity=f['activity_seconds']))
                chunks = split_islands(vad, 3.)
                recs = by_task.get(sid, [])
                assert len(recs) == 2 * len(chunks)
                for j, (a,b,_) in enumerate(chunks):
                    lo, hi = crop_span(a,b,len(x)/rate,.4)
                    for r in recs[2*j:2*j+2]:
                        assert abs(r['duration'] - (hi-lo)) < 1e-7
                        scores.append(dict(split=split, duration=round(b-a, 6), label=r['label'],
                                           score=r['score'], valid=r['embedding_valid'],
                                           db=rms_db(x[round(a*rate):round(b*rate)])))
    assert len(rows) == 994 and len(scores) == 6426
    return rows, scores, {str(p.relative_to(LOCAL).as_posix()):file_hash(p) for p in inputs}


def totals(rows):
    return np.array([sum(r[k] for r in rows) for k in ('n','delta')], dtype=int)


def effect(v):
    return 100 * v[...,1] / v[...,0]


def interval(values):
    a,b = np.percentile(values,[2.5,97.5])
    return {'low_pp':a, 'high_pp':b}


def interactions(present):
    rng = np.random.default_rng(SEED)
    estimates, samples, sessions, pairs, strata = {}, {}, [], [], []
    for split, rs in group(present, 'split').items():
        clusters = group(rs,'session')
        draws = rng.integers(len(clusters), size=(DRAWS, len(clusters)))
        for reg in REGS:
            rr = [r for r in rs if r['registration']==reg]
            blocks = []
            for session, sub in group(rr,'session').items():
                windows = group(sub,'window')
                assert len(windows) == 8 and all(len(v)==2 for v in windows.values())
                w = np.stack([totals(x) for x in windows.values()])
                bs = w[rng.integers(8, size=(20000,8))].sum(axis=1)
                v = w.sum(axis=0)
                blocks.append(v)
                sessions.append(dict(split=split, session=session, pair=sub[0]['pair'], registration=reg,
                                     chars=v[0], error_change=v[1], effect_pp=effect(v),
                                     **interval(effect(bs[bs[:,0]>0])),
                                     omit_session_pp=effect(totals(rr)-v)))
            estimates[split,reg] = effect(totals(rr))
            samples[split,reg] = effect(np.stack(blocks)[draws].sum(axis=1))
            for pair, sub in group(rr, 'pair').items():
                v = totals(sub)
                pairs.append(dict(split=split, pair=pair, registration=reg, sessions=len(group(sub,'session')),
                                  chars=v[0], error_change=v[1], effect_pp=effect(v),
                                  omit_pair_pp=effect(totals(rr)-v)))
            for key in ('target_sec','target_db','overlap'):
                if key=='overlap':
                    labels = ['yes' if r[key] else 'no' for r in rr]
                else:
                    q = np.quantile([r[key] for r in rr if r[key] is not None], [.25,.75])
                    labels = ['missing' if r[key] is None else ('Q1','Q2-3','Q4')[np.searchsorted(q,r[key])] for r in rr]
                for label in sorted(set(labels)):
                    sub = [r for r,l in zip(rr,labels) if l==label]
                    n,d = totals(sub)
                    strata.append(dict(split=split,registration=reg,variable=key,level=label,tasks=len(sub),
                                       chars=n,error_change=d,effect_pp=100*d/n if n else None))
    def contrasts(m):
        a,b = [m['Eval2',reg]-m['Eval1',reg] for reg in REGS]
        return [a,b,b-a]
    names = ['Eval2_minus_Eval1_same','Eval2_minus_Eval1_wrong','set_by_registration_wrong_minus_same']
    results = [dict(contrast=name,effect_pp=v,**interval(s)) for name,v,s in zip(names,contrasts(estimates),contrasts(samples))]
    save('interactions',results)
    save('sessions',sessions)
    save('speaker_pairs',pairs)
    save('strata',strata)
    print(results)


def paired_counts(rows):
    out = {'controls':len(rows)}
    for key, raw, gate in [('neither',0,0),('fallback_only',1,0),('gate_only',0,1),('both',1,1)]:
        out[key] = sum((r['fu']>0)==raw and (r['gu']>0)==gate for r in rows)
    for k in ('fu','gu'):
        units = [r[k] for r in rows if r[k]]
        out[k+'_total'] = sum(units)
        out[k+'_mean_all'] = sum(units)/len(rows)
        out[k+'_mean_nonempty'] = np.mean(units) if units else None
        out[k+'_max'] = max(units,default=0)
    return out


def risk(rows):
    table, curve, budget = [], [], []
    for split, ss in subsets(rows):
        for reg, rr in group(ss,'registration').items():
            absent = [r for r in rr if r['kind']=='target_absent']
            present = [r for r in rr if r['kind']=='conversation']
            base = dict(split=split, registration=reg)
            stats = paired_counts(absent)
            table.append(dict(base, stratum='all', **stats))
            for k in ('other_sec','energy'):
                mid = np.median([r[k] for r in absent])
                for high in (False,True):
                    sub = [r for r in absent if (r[k]>mid)==high]
                    if sub:
                        table.append(dict(base, stratum=k+('_high' if high else '_low'), **paired_counts(sub)))
            n = sum(r['n'] for r in present)
            cap = stats['both'] + stats['gate_only']
            for k in ('activity','energy','vad'):
                candidates = []
                levels = sorted({r[k] for r in rr} | ({0.,.1} if k!='energy' else set()))
                for threshold in levels + [np.nextafter(levels[-1],np.inf)]:
                    err = sum(r['f'] if r[k]>=threshold else r['n'] for r in present)
                    count = sum(r[k]>=threshold and r['fu']>0 for r in absent)
                    point = dict(base,score=k,threshold=threshold,controls=len(absent),nonempty=count,
                                 false_output_pct=100*count/len(absent),cer_pct=100*err/n,
                                 released_conversations=sum(r[k]>=threshold for r in present))
                    curve.append(point)
                    if (k=='activity' and threshold==.1) or (k!='activity' and count<=cap):
                        candidates.append(point)
                budget.append(dict(candidates[0],recorded_gate_cer_pct=100*sum(r['g'] for r in present)/n,
                                   recorded_gate_count=cap))
    save('absent_pairs',table)
    save('release_cost_curve',curve)
    save('release_budget',budget)


def verification(scores):
    curve = []
    for split, ss in group(scores,'split').items():
        q = np.quantile([r['db'] for r in ss if r['duration']<1 and r['label']=='same'], .25)
        for r in ss:
            r['low'] = r['db'] <= q
    for split, ss in subsets(scores):
        edges = [0,.2,.4,.6,.8,1,1.5,2,3.01]
        slices = {'all':ss, 'short':[r for r in ss if r['duration']<1],
                  'long':[r for r in ss if r['duration']>=1]}
        slices.update({f'{a}-{b}':[r for r in ss if a<=r['duration']<b] for a,b in zip(edges,edges[1:])})
        for label in ('low','other'):
            slices['short_'+label] = [r for r in slices['short'] if r['low']==(label=='low')]
        for name, sub in slices.items():
            for t in np.arange(0, 101, 5)/100:
                row = dict(split=split,duration_bin=name,cutoff=t)
                for k in ('same','different','overlap'):
                    r = [x for x in sub if x['label']==k]
                    accepted = sum(x['valid'] and x['score']>=t for x in r)
                    row.update({k+'_n':len(r), k+'_accepted':accepted,
                                k+'_pct':100*accepted/len(r) if r else None})
                curve.append(row)
    save('verification_curve',curve)


def main():
    rows, scores, digests = read_inputs()
    interactions([r for r in rows if r['kind']=='conversation'])
    risk(rows)
    verification(scores)
    manifest = dict(input_sha256=digests,session_draws=DRAWS,window_draws=20000,seed=SEED,
                    frozen_routes_modified=False,scope='Original paired cohort, post-hoc analyses')
    (OUT/'analysis.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':
    main()
