"""Associate short/low-energy deletion with observable proposal and processing layers."""
from collections import defaultdict
import numpy as np
import soundfile as sf
from scripts.target_benchmark.protocol import ROOT,load_json,dump_json,intersection_seconds
from scripts.target_benchmark.stage2 import paths
from scripts.target_benchmark.stage5_raw import config,raw_intervals
from scripts.target_benchmark.analyze import utterance_features,write_csv
from scripts.target_benchmark.stage2_diagnostics import attribute_sdi


def main():
    c=config();base,local,public=paths(c);examples={e['id']:e for e in load_json(ROOT/base['data_dir']/'examples.json')}
    parents={(p['source_id'],p['registration']):p for p in load_json(ROOT/base['results_dir']/'tasks.json') if p['method']=='wesep_verify'}
    edge=load_json(ROOT/load_json(ROOT/c['stage2_config'])['public_dir']/'strata_protocol.json')['low_energy_dev_q25_relative_db']
    variant=next(v for v in c['variants'] if v['name']=='raw_all_03');records=[];groups=defaultdict(list)
    for phase in ('development','evaluation'):
        path=local/('predictions_'+phase+'.json')
        if not path.exists():continue
        pp=load_json(path)
        for p in pp:
            if p['method'] not in ('hard_025','raw_all_03') or p['kind']!='conversation' or p['registration']!='same_session':continue
            e=examples[p['source_id']];features=utterance_features(e);at=attribute_sdi(e,p['prediction'],features)
            islands=load_json(local/'island_features'/(parents[e['id'],'same_session']['id']+'.json'))['islands']
            vad=[[s['start'],s['end']] for s in islands];eligible=raw_intervals(islands,variant,c)
            parent=sf.read(ROOT/parents[e['id'],'same_session']['audio'],dtype='float32')[0];out=sf.read(ROOT/p['audio'],dtype='float32')[0]
            for f,a in zip(features,at):
                lo,hi=round(f['start']*16000),round(f['end']*16000);duration=f['duration']
                coverage=intersection_seconds(vad,f['start'],f['end'])/duration;approved=intersection_seconds(eligible,f['start'],f['end'])/duration
                parentzero=not bool(np.any(parent[lo:hi]));outzero=not bool(np.any(out[lo:hi]))
                if coverage<=.1:layer='raw_vad_coverage_le_10pct'
                elif approved<=.1:layer='raw_identity_approved_coverage_le_10pct'
                elif parentzero:layer='verified_parent_zero_despite_raw_identity'
                elif outzero:layer='output_zero_despite_raw_identity'
                else:layer='nonzero_output_with_raw_identity'
                r=dict(phase=phase,method=p['method'],source_id=e['id'],utterance_id=f['utterance_id'],reference_units=f['characters'],
                    deletions=a['deletions'],raw_vad_coverage=coverage,identity_approved_coverage=approved,verified_parent_zero=parentzero,output_zero=outzero,
                    short_le_1s=duration<=1,low_energy=f['relative_to_enrollment_db']<=edge,associated_layer=layer)
                records.append(r)
                for label in ['all']+(['short_le_1s'] if r['short_le_1s'] else [])+(['low_energy'] if r['low_energy'] else []):groups[phase,p['method'],label,layer].append(r)
    rows=[]
    for (phase,method,stratum,layer),rr in sorted(groups.items()):
        rows.append(dict(phase=phase,method=method,stratum=stratum,associated_layer=layer,utterances=len(rr),reference_units=sum(r['reference_units'] for r in rr),deletions=sum(r['deletions'] for r in rr),output_zero_utterances=sum(r['output_zero'] for r in rr)))
    write_csv(public/'layer_association.csv',rows);write_csv(public/'utterance_layer_association.csv',records)
    dump_json(public/'layer_association_protocol.json',dict(identity_threshold=.3,coverage_threshold=.1,
        order=['raw VAD support','local raw identity-approved support','verified parent zero','output zero','nonzero output'],
        interpretation='Hierarchical association using annotation intervals. Deletions use utterance text alignment. Categories locate inspection priorities and share context with competitor speech.',
        gains='Raw fallback peak match preserves relative raw amplitude. Parent and raw mixture are distinct sources.'))
    print('LAYER ASSOCIATION',len(records),flush=True)

if __name__=='__main__':main()
