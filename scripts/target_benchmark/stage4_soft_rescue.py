"""Exploratory development-only deletion rescue relative to the stronger hard gate."""
from scripts.target_benchmark.protocol import load_json,dump_json,file_hash
from scripts.target_benchmark.stage2 import ROOT,paths
from scripts.target_benchmark.stage4_soft import CONFIG
from scripts.target_benchmark.stage4_analysis import read_csv


def choose_rescue(rows):
    lookup={(r['method'],r['kind']):r for r in rows};base=lookup['hard_025','conversation']
    eligible=[]
    for (name,kind),r in lookup.items():
        if kind!='conversation' or name in ('cosine_original','hard_025'):continue
        if (float(r['cer'])<=float(base['cer'])+.005 and int(r['deletions'])<int(base['deletions'])
            and int(r['short_deletions'])<=int(base['short_deletions'])
            and int(r['low_energy_deletions'])<=int(base['low_energy_deletions'])
            and float(lookup[name,'target_absent']['empty_ref_nonempty_output_rate'])<=float(lookup['hard_025','target_absent']['empty_ref_nonempty_output_rate'])+.05
            and float(lookup[name,'synthetic_silence']['empty_ref_nonempty_output_rate'])<=float(lookup['hard_025','synthetic_silence']['empty_ref_nonempty_output_rate'])):
            eligible.append(r)
    return min(eligible,key=lambda r:(int(r['deletions']),float(r['cer']),r['method']))['method'] if eligible else None


def main():
    c=load_json(ROOT/CONFIG);_,local,public=paths(c)
    selected=load_json(local/'selected.json')
    if not (local/'selected_initial.json').exists():dump_json(local/'selected_initial.json',selected)
    initial=load_json(local/'selected_initial.json');name=choose_rescue(read_csv(public/'development_summary.csv'))
    result=dict(initial,additional_deletion_rescue=name,
        initial_evaluate_variants=initial['evaluate_variants'],
        evaluate_variants=sorted(set(initial['evaluate_variants'])|({name} if name else set())),
        rescue_selection={'source_sha256':file_hash(__file__),
            'timing':'Criterion added after observing development soft-screen results. No new soft-candidate evaluation scores had been read.',
            'baseline':'hard_025','maximum_cer_increase':.005,'maximum_absent_nonempty_increase':.05,
            'deletion_constraint':'Strictly lower total D, no higher short or low-energy D, and no higher silence nonempty rate.',
            'order':'Lowest total D, then CER, then method name.'})
    dump_json(local/'selected.json',result);dump_json(public/'selected.json',result)
    dump_json(public/'selection_history.json',{'initial':initial,'updated':result})
    print('ADDITIONAL DEVELOPMENT RESCUE',name,flush=True)

if __name__=='__main__':main()
