"""Sensitivity-only reaggregation of frozen routing and ASR rows at gate durations.

For thresholds at or above the frozen 0.1 s gate, decoded outputs on released
items come from the exact recorded presence-gate rows. Below 0.1 s, the 0.1 s
gate rows are reused for items they released, and the raw-fallback rows supply
items that would have been suppressed only by the 0.1 s gate.
"""
from __future__ import annotations
import csv,hashlib,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
LOCAL=ROOT/'results/local/target_speaker_v1/stage7'
PUBLIC=ROOT/'results/public/target_speaker_v1/stage7'
THRESHOLDS=(0.0,0.05,0.1,0.2,0.5)
BASE_GATE=.1
REPS=50_000
SEED=20261227

def load(name): return json.loads((LOCAL/name/f'results_{name}.json').read_text(encoding='utf-8'))
def metric(obj,kind,reg,threshold):
    rows=obj['rows']
    raw={r['source_id']:r for r in rows if r['method']=='raw_all_03' and r['kind']==kind and r['registration']==reg}
    gated={r['source_id']:r for r in rows if r['method']=='raw_all_03_presence_gate' and r['kind']==kind and r['registration']==reg}
    if set(raw)!=set(gated):raise ValueError('Raw and frozen-gate tasks differ')
    selected={}
    for key,r in raw.items():
        g=gated[key]
        activity=float(r['activity_seconds'])
        if activity < threshold:
            selected[key]=(r,True)
        elif threshold==0.0 or (threshold<BASE_GATE and activity<BASE_GATE):
            selected[key]=(r,False)
        else:
            selected[key]=(g,False)
    by={}
    for sid in sorted({r['session'] for r,_ in selected.values()}):
        xs=[(r,sup) for r,sup in selected.values() if r['session']==sid]
        if kind=='conversation':
            refs=sum(r['reference_units'] for r,_ in xs)
            num=sum(r['reference_units'] if sup else r['errors'] for r,sup in xs)
            by[sid]={'num':num,'den':refs,'tasks':len(xs),'suppressed':sum(sup for _,sup in xs)}
        else:
            nonempty=sum((not sup) and r['hypothesis_units']>0 for r,sup in xs)
            units=sum(0 if sup else r['hypothesis_units'] for r,sup in xs)
            by[sid]={'num':nonempty,'den':len(xs),'units':units,'tasks':len(xs),'suppressed':sum(sup for _,sup in xs)}
    num=sum(r['num'] for r in by.values());den=sum(r['den'] for r in by.values())
    return by,{'num':num,'den':den,'value_percent':100*num/den,'tasks':sum(r['tasks'] for r in by.values()),
               'suppressed_tasks':sum(r['suppressed'] for r in by.values()),
               'output_units':sum(r.get('units',0) for r in by.values())}
def boot(groups,rng):
    draws=np.empty(REPS)
    for i in range(REPS):
        n=d=0
        for items in groups.values():
            for j in rng.integers(0,len(items),size=len(items)):
                r=items[int(j)];n+=r['num'];d+=r['den']
        draws[i]=100*n/d
    return [float(v) for v in np.quantile(draws,[.025,.975])]
def main():
    data={s:load(s) for s in ('eval1','eval2')};rng=np.random.default_rng(SEED);out=[]
    for threshold in THRESHOLDS:
        for kind,regs in [('conversation',['same_session','wrong_speaker']),('target_absent',['same_session','wrong_speaker'])]:
            per={}
            for split,obj in data.items():
                for reg in regs:
                    by,sm=metric(obj,kind,reg,threshold);per[(split,reg)]=(by,sm)
            for reg in regs:
                by_eval={s:per[(s,reg)][0] for s in data}
                _,pooled=metric({'rows':[r for obj in data.values() for r in obj['rows']]},kind,reg,threshold)
                ci_split={s:boot({s:list(by.values())},rng) for s,by in by_eval.items()}
                ci_pool=boot({s:list(by.values()) for s,by in by_eval.items()},rng)
                for split,sm in [(s,per[(s,reg)][1]) for s in data]+[('Eval1+Eval2',pooled)]:
                    ci=ci_pool if split=='Eval1+Eval2' else ci_split[split]
                    out.append({'activity_threshold_seconds':threshold,'kind':kind,'registration':reg,'split':split,
                        'tasks':sm['tasks'],'score_percent':sm['value_percent'],'ci95_low':ci[0],'ci95_high':ci[1],
                        'suppressed_tasks':sm['suppressed_tasks'],'output_units':sm['output_units']})
    PUBLIC.mkdir(parents=True,exist_ok=True);path=PUBLIC/'gate_duration_sensitivity.csv'
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
    report={'analysis':'post-hoc sensitivity of the frozen activity-duration release rule',
        'thresholds_seconds':THRESHOLDS,'routing_or_asr_outputs_changed':False,'threshold_selected_or_promoted':False,
        'reconstruction':'For 0.1 s and larger thresholds, exact recorded frozen-gate decodes are used when released. Below 0.1 s, frozen-gate decodes are used when already released and raw-fallback decodes supply the additional items released by the lower threshold. Any item below the tested threshold is assigned an empty transcript.',
        'bootstrap':'percentile session bootstrap, sessions sampled within Eval1 and Eval2 strata','replicates':REPS,'seed':SEED,
        'input_sha256':{s:hashlib.sha256((LOCAL/s/f'results_{s}.json').read_bytes()).hexdigest() for s in data},
        'output':'gate_duration_sensitivity.csv'}
    (PUBLIC/'gate_duration_sensitivity.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    for r in out:
        if r['split']=='Eval1+Eval2':print(r)
if __name__=='__main__':main()
