"""Analyze the exploratory deterministic cosine-run comparator."""
from collections import defaultdict
import numpy as np
from scripts.target_benchmark.protocol import load_json,dump_json,intersection_seconds
from scripts.target_benchmark.stage2 import ROOT,paths,score_row
from scripts.target_benchmark.stage3 import inputs
from scripts.target_benchmark.stage3_analysis import diagnostics
from scripts.target_benchmark.stage1_analysis import interval_subtract
from scripts.target_benchmark.analyze import paired_bootstrap,write_csv


def main():
    c=load_json(ROOT/'configs/target_speaker_stage3.json');base,local,public,d,x,y=inputs(c);sp=public/'simple_control'
    examples={e['id']:e for e in load_json(ROOT/base['data_dir']/'examples.json')}
    raw=load_json(ROOT/base['results_dir']/'predictions.json');old=[p for p in raw if p['split']=='evaluation']
    simple=[p for p in load_json(local/'simple_control/all_predictions.json') if p['split']=='evaluation']
    augmented=[dict(p,seed='deterministic_rule',variant='combined') for p in simple]
    diagnostics(c,examples,old,augmented,sp)
    baselines={}
    for name,pp in [('wesep_verify',[p for p in old if p['method']=='wesep_verify']),
            ('wesep_verify_zero_guard',None)]:
        if pp is None:
            import csv
            with (public/'zero_guard_per_task.csv').open(encoding='utf8',newline='') as h:
                rr=list(csv.DictReader(h))
            for r in rr:
                for k in ('errors','reference_units'):r[k]=int(r[k])
        else:rr=[score_row(p,p['prediction'],examples[p['source_id']]) for p in pp]
        baselines[name]=[r for r in rr if r['kind']=='conversation' and r['registration']=='same_session']
    candidate=[score_row(p,p['prediction'],examples[p['source_id']]) for p in simple if p['kind']=='conversation' and p['registration']=='same_session']
    out=[]
    for name,a in baselines.items():
        for unit in ('session','speaker_pair'):
            for seed in c['bootstrap_seeds']:
                r=paired_bootstrap(a,candidate,unit,base['bootstrap_replicates'],seed)
                r['direction']='simple cosine rule minus '+name
                out.append({'baseline':name,'bootstrap_seed':seed,**r,
                    'scope':'Exploratory comparator after main results. Two-pair bootstrap is descriptive.'})
    dump_json(sp/'baseline_comparison.json',out)
    lookup={(p['source_id'],p['registration']):p for p in old if p['method']=='wesep_verify'}
    sl={(p['source_id'],p['registration']):p for p in simple}
    arrays=np.load(local/'probabilities.npz');groups=defaultdict(list)
    for r in d['rows']:
        if r['partition']!='evaluation' or r['registration']!='same_session' or r['kind']!='conversation':continue
        key=r['source_id'],r['registration'];removed=interval_subtract(lookup[key]['retained_intervals'],sl[key]['retained_intervals'])
        frame_mask=np.array([intersection_seconds(removed,a,b)>.01 for a,b in r['spans']])
        for seed in c['training_seeds']:
            p=arrays['frame_'+str(seed)][r['start']:r['end']];yy=y[r['start']:r['end']]
            for part in ('evaluation',r['subset']):
                for label in (0,1):
                    vals=p[frame_mask&(yy==label)]
                    groups[(seed,part,label)].extend(vals.tolist())
    rows=[]
    for (seed,part,label),pp in sorted(groups.items()):
        rows.append({'training_seed':seed,'partition':part,'frame_target_label':label,'frames':len(pp),
            'mean_probability':float(np.mean(pp)) if pp else None,
            'fraction_probability_ge_selected_cut':float(np.mean(np.array(pp)>=.3)) if pp else None})
    write_csv(sp/'probability_veto_diagnostic.csv',rows)
    print('SIMPLE ANALYSIS COMPLETE',flush=True)

if __name__=='__main__':main()
