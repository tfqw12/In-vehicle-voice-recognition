"""Separate zero-waveform guard effects from learned conservative masking."""
from collections import defaultdict
from scripts.target_benchmark.protocol import load_json,dump_json
from scripts.target_benchmark.stage2 import ROOT,paths,score_row
from scripts.target_benchmark.stage3 import risk_components
from scripts.target_benchmark.analyze import metrics,write_csv,paired_bootstrap
import numpy as np
import soundfile as sf


def main():
    c=load_json(ROOT/'configs/target_speaker_stage3.json');base,local,public=paths(c)
    examples={e['id']:e for e in load_json(ROOT/base['data_dir']/'examples.json')}
    old=[p for p in load_json(ROOT/base['results_dir']/'predictions.json') if p['split']=='evaluation' and p['method']=='wesep_verify']
    guard=[]
    for p in old:
        zero=not bool(np.any(sf.read(ROOT/p['audio'],dtype='float32')[0]))
        guard.append(dict(p,method='wesep_verify_zero_guard',prediction='' if zero else p['prediction'],zero_guard=zero))
    fresh=load_json(local/'predictions_evaluation.json');groups=defaultdict(list);scored=[]
    for p in guard:
        r=score_row(p,p['prediction'],examples[p['source_id']]);scored.append(r)
        for part in ('evaluation',r['subset']):groups[(part,r['kind'],r['registration'])].append(r)
    summary=[{'partition':part,'kind':kind,'registration':reg,'method':'wesep_verify_zero_guard',**metrics(rr),
        'registered_speaker_cer':sum(r['registered_errors'] or 0 for r in rr)/sum(r['registered_reference_units'] or 0 for r in rr) if sum(r['registered_reference_units'] or 0 for r in rr) else None} for (part,kind,reg),rr in sorted(groups.items())]
    write_csv(public/'zero_guard_summary.csv',summary)
    write_csv(public/'zero_guard_per_task.csv',scored)
    comparisons=[]
    for seed in c['training_seeds']:
        pp=[p for p in fresh if p['seed']==seed and p['variant']=='combined' and p['registration']=='same_session']
        rr=[score_row(p,p['prediction'],examples[p['source_id']]) for p in pp]
        gg=[r for r in scored if r['registration']=='same_session']
        risk=risk_components(rr,c);gr=risk_components(gg,c)
        a=[r for r in gg if r['kind']=='conversation'];b=[r for r in rr if r['kind']=='conversation']
        for bs in c['bootstrap_seeds']:
            z=paired_bootstrap(a,b,'session',base['bootstrap_replicates'],bs)
            z['direction']='learned masking minus zero-guard baseline'
            comparisons.append({'training_seed':seed,'bootstrap_seed':bs,**z,
                'absent_nonempty_difference':risk['absent_nonempty']-gr['absent_nonempty'],
                'silence_nonempty_difference':risk['silence_nonempty']-gr['silence_nonempty']})
    dump_json(public/'learning_vs_zero_guard.json',comparisons)
    pair_boot=[]
    raw=[score_row(p,p['prediction'],examples[p['source_id']]) for p in old if p['registration']=='same_session' and p['kind']=='conversation']
    for seed in c['training_seeds']:
        rr=[score_row(p,p['prediction'],examples[p['source_id']]) for p in fresh if p['seed']==seed and p['variant']=='combined' and p['registration']=='same_session' and p['kind']=='conversation']
        for bs in c['bootstrap_seeds']:
            z=paired_bootstrap(raw,rr,'speaker_pair',base['bootstrap_replicates'],bs)
            z['direction']='learned router minus wesep_verify'
            pair_boot.append({'training_seed':seed,'bootstrap_seed':bs,**z,'scope':'Two speaker-pair clusters. Descriptive uncertainty.'})
    dump_json(public/'speaker_pair_bootstrap.json',pair_boot)
    zero_groups=defaultdict(list)
    for p in guard:
        if p['zero_guard']:zero_groups[(p['kind'],p['registration'])].append(p)
    zero_summary=[]
    for (kind,reg),pp in sorted(zero_groups.items()):
        zz=[score_row(p,p['prediction'],examples[p['source_id']]) for p in pp]
        zero_summary.append({'kind':kind,'registration':reg,'tasks':len(pp),
            'reference_units':sum(z['reference_units'] for z in zz),
            'original_reference_present_tasks':sum(z['reference_units']>0 for z in zz)})
    dump_json(public/'zero_guard_audit.json',{'tasks':len(guard),'zero_waveforms':sum(p['zero_guard'] for p in guard),
        'zero_waveform_groups':zero_summary,
        'policy':'Bypass ASR iff every float32 sample of the frozen verified waveform is exactly zero.',
        'scope':'Deterministic comparator separates exact-silence hallucination avoidance from learned segment suppression.'})
    print('ZERO GUARD CONTROL COMPLETE',flush=True)

if __name__=='__main__':main()
