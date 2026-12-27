"""Post-hoc paired audit for frozen Stage-7 external results.

Reads local task-level count summaries only. It does not access hypotheses,
change routing, alter thresholds, or rewrite frozen benchmark outputs.
"""
from __future__ import annotations
import csv, hashlib, json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
LOCAL=ROOT/'results/local/target_speaker_v1/stage7'
PUBLIC=ROOT/'results/public/target_speaker_v1/stage7'
METHODS=('hard_025','raw_all_03')
REPS=50_000
SEED=20261226


def load(name):
    path=LOCAL/name/f'results_{name}.json'
    return json.loads(path.read_text(encoding='utf-8'))


def rows_by_session(obj, kind, registration):
    rows=[r for r in obj['rows'] if r['kind']==kind and r['registration']==registration and r['method'] in METHODS]
    maps={m:{r['source_id']:r for r in rows if r['method']==m} for m in METHODS}
    if set(maps[METHODS[0]]) != set(maps[METHODS[1]]):
        raise ValueError(f"unpaired task IDs in {obj['split']} {kind}/{registration}")
    if not maps[METHODS[0]]: raise ValueError(f"empty group {obj['split']} {kind}/{registration}")
    for task_id in maps[METHODS[0]]:
        a,b=(maps[m][task_id] for m in METHODS)
        for k in ('reference_units','session','speaker'):
            if a[k] != b[k]: raise ValueError(f"paired {k} mismatch for {task_id}")
    by={}
    for sid in sorted({r['session'] for r in maps[METHODS[0]].values()}):
        ids=sorted(k for k,r in maps[METHODS[0]].items() if r['session']==sid)
        entry={'tasks':len(ids),'reference_units':sum(maps[METHODS[0]][k]['reference_units'] for k in ids)}
        for method in METHODS:
            rr=[maps[method][k] for k in ids]
            entry[method]={
                'substitutions':sum(r['substitutions'] for r in rr),
                'deletions':sum(r['deletions'] for r in rr),
                'insertions':sum(r['insertions'] for r in rr),
                'errors':sum(r['errors'] for r in rr),
                'reference_units':sum(r['reference_units'] for r in rr),
                'nonempty':sum(r['hypothesis_units']>0 for r in rr) if kind!='conversation' else None,
                'output_units':sum(r['hypothesis_units'] for r in rr) if kind!='conversation' else None,
            }
        by[sid]=entry
    return maps,by


def group_summary(maps, kind):
    out={}
    for method in METHODS:
        rr=list(maps[method].values())
        ref=sum(r['reference_units'] for r in rr)
        s=sum(r['substitutions'] for r in rr); d=sum(r['deletions'] for r in rr); ins=sum(r['insertions'] for r in rr)
        out[method]={'tasks':len(rr),'reference_units':ref,'substitutions':s,'deletions':d,'insertions':ins,'errors':s+d+ins,
                     'cer_percent':100*(s+d+ins)/ref if ref else None,
                     'nonempty_tasks':sum(r['hypothesis_units']>0 for r in rr) if kind!='conversation' else None,
                     'nonempty_rate_percent':100*sum(r['hypothesis_units']>0 for r in rr)/len(rr) if kind!='conversation' else None,
                     'output_units':sum(r['hypothesis_units'] for r in rr) if kind!='conversation' else None}
    return out


def ci_for_clusters(clusters,kind,rep_rng,reps=REPS):
    names=sorted(clusters)
    draws=np.empty(reps)
    for i in range(reps):
        sums={m:{'s':0,'d':0,'i':0,'ref':0,'nonempty':0,'units':0,'tasks':0} for m in METHODS}
        for name in names:
            items=clusters[name]
            for j in rep_rng.integers(0,len(items),size=len(items)):
                row=items[int(j)]
                for m in METHODS:
                    x=row[m]
                    sums[m]['s']+=x['substitutions']; sums[m]['d']+=x['deletions']; sums[m]['i']+=x['insertions']; sums[m]['ref']+=x['reference_units']
                    sums[m]['nonempty']+=x['nonempty'] or 0; sums[m]['units']+=x['output_units'] or 0
                    sums[m]['tasks']+=row['tasks']
        if kind=='conversation':
            draws[i]=100*((sums['raw_all_03']['s']+sums['raw_all_03']['d']+sums['raw_all_03']['i'])/sums['raw_all_03']['ref']-(sums['hard_025']['s']+sums['hard_025']['d']+sums['hard_025']['i'])/sums['hard_025']['ref'])
        else:
            draws[i]=100*(sums['raw_all_03']['nonempty']/sums['raw_all_03']['tasks']-sums['hard_025']['nonempty']/sums['hard_025']['tasks'])
    return [float(q) for q in np.quantile(draws,[.025,.975])]


def main():
    datasets={n:load(n) for n in ('eval1','eval2')}
    rng=np.random.default_rng(SEED)
    summaries=[]; sessions=[]; detail={}
    for split,obj in datasets.items():
        detail[split]={}
        for kind,regs in [('conversation',['same_session','wrong_speaker']),('target_absent',['same_session','wrong_speaker'])]:
            for reg in regs:
                maps,by=rows_by_session(obj,kind,reg)
                sm=group_summary(maps,kind)
                groups={split:[by[s] for s in sorted(by)]}
                interval=ci_for_clusters(groups,kind,rng)
                detail[split][f'{kind}/{reg}']={'summary':sm,'paired_difference_ci_percent_points':interval}
                for method,v in sm.items():
                    summaries.append({'split':obj['split'],'kind':kind,'registration':reg,'method':method,**v,
                                      'raw_minus_hard_ci_low_pp':interval[0] if method=='raw_all_03' else '',
                                      'raw_minus_hard_ci_high_pp':interval[1] if method=='raw_all_03' else ''})
                for idx,sid in enumerate(sorted(by),1):
                    ent=by[sid]
                    row={'split':obj['split'],'anonymous_session':f"{obj['split']}-{idx:02d}",'kind':kind,'registration':reg,'tasks':ent['tasks'],'reference_units':ent['reference_units']}
                    for method in METHODS:
                        x=ent[method]
                        for k,v in x.items(): row[f'{method}_{k}']=v
                        if kind=='conversation': row[f'{method}_cer_percent']=100*x['errors']/x['reference_units'] if x['reference_units'] else None
                        else: row[f'{method}_nonempty_rate_percent']=100*x['nonempty']/ent['tasks']
                    if kind=='conversation':
                        row['fallback_minus_hard_cer_pp']=100*(ent['raw_all_03']['errors']-ent['hard_025']['errors'])/ent['reference_units']
                    else:
                        row['fallback_minus_hard_nonempty_pp']=100*(ent['raw_all_03']['nonempty']-ent['hard_025']['nonempty'])/ent['tasks']
                    sessions.append(row)
    # Stratified bootstrap over sessions, retaining the Eval1 and Eval2 sample counts.
    for kind,regs in [('conversation',['same_session','wrong_speaker']),('target_absent',['same_session','wrong_speaker'])]:
        for reg in regs:
            all_groups={}
            pooled_maps={m:{} for m in METHODS}
            for split,obj in datasets.items():
                maps,by=rows_by_session(obj,kind,reg)
                all_groups[split]=[by[s] for s in sorted(by)]
                for m in METHODS: pooled_maps[m].update(maps[m])
            sm=group_summary(pooled_maps,kind)
            ci=ci_for_clusters(all_groups,kind,rng)
            detail.setdefault('combined',{})[f'{kind}/{reg}']={'summary':sm,'paired_difference_ci_percent_points':ci,
                                                                'bootstrap':'sessions resampled within Eval1 and Eval2 strata'}
            for method,v in sm.items():
                summaries.append({'split':'Eval1+Eval2','kind':kind,'registration':reg,'method':method,**v,
                                  'raw_minus_hard_ci_low_pp':ci[0] if method=='raw_all_03' else '',
                                  'raw_minus_hard_ci_high_pp':ci[1] if method=='raw_all_03' else ''})
    PUBLIC.mkdir(parents=True,exist_ok=True)
    with (PUBLIC/'external_core_comparison.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(summaries[0]));w.writeheader();w.writerows(summaries)
    with (PUBLIC/'external_core_session_differences.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=sorted(set().union(*(row.keys() for row in sessions))));w.writeheader();w.writerows(sessions)
    report={'analysis':'post-hoc paired comparison of frozen external benchmark outputs','routing_or_thresholds_changed':False,
            'methods':{'hard_025':'WeSep extraction with frozen 0.25 hard suppression','raw_all_03':'same hard-0.25 output with eligible original-mixture islands added using the frozen 0.30 similarity rule'},
            'paired_unit':'same task, enrollment and Qwen3-ASR-0.6B setup','bootstrap_sessions':True,'replicates':REPS,'seed':SEED,
            'interval':'percentile 95% intervals for fallback minus hard 0.25, resampling sessions within each evaluation set',
            'comparisons':detail,
            'input_sha256':{n:hashlib.sha256((LOCAL/n/f'results_{n}.json').read_bytes()).hexdigest() for n in datasets},
            'public_outputs':['external_core_comparison.csv','external_core_session_differences.csv']}
    (PUBLIC/'external_core_comparison.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(detail.get('combined',{}),ensure_ascii=False,indent=2))

if __name__=='__main__': main()
