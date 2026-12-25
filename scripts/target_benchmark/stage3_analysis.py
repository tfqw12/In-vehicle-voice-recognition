"""Matched failure, registration and same-gain retention diagnostics for Stage 3."""
from collections import defaultdict
import csv
import numpy as np
import soundfile as sf
from scripts.target_benchmark.stage2 import ROOT,paths,score_row,subset
from scripts.target_benchmark.protocol import load_json,dump_json,merge_intervals,intersection_seconds,fingerprint
from scripts.target_benchmark.analyze import metrics,write_csv,utterance_features
from scripts.target_benchmark.stage2_diagnostics import attribute_sdi,energy_retention
from scripts.target_benchmark.stage1_analysis import source_sir,sir_bin,overlap_bin,interval_subtract


def diagnostics(c,examples,old,fresh,public):
    base,local,_=paths(c)
    parents={(p['source_id'],p['registration']):p for p in old if p['method']=='wesep_verify'}
    strata=defaultdict(list);uf={};decisions=defaultdict(dict);energy=[];utterances=[];scored=[]
    c2=load_json(ROOT/c['stage2_config']);frozen_strata=load_json(ROOT/c2['public_dir']/'strata_protocol.json')
    edge=frozen_strata['low_energy_dev_q25_relative_db'];sir_edges=frozen_strata['sir_dev_p10_p50_p90_db']
    source_stats={};cache_audio={}
    for e in examples.values():
        if e['split']!='evaluation' or e['kind']!='conversation':continue
        target=merge_intervals([(z['start'],z['end']) for z in e['intervals'] if z['speaker']==e['target_speaker']])
        comp=merge_intervals([(z['start'],z['end']) for z in e['intervals'] if z['speaker']!=e['target_speaker']])
        wave=sf.read(ROOT/e['audio'],dtype='float32')[0]
        ratio=sum(intersection_seconds(comp,a,b) for a,b in target)/max(sum(b-a for a,b in target),1e-9)
        source_stats[e['id']]={'sir':source_sir(wave,target,comp),'overlap':ratio,'target':target,'comp':comp}
    for p in fresh:
        e=examples[p['source_id']];s=score_row(p,p['prediction'],e);scored.append(s)
        decisions[(p['source_id'],p['registration'],p['variant'])][p['seed']]=(fingerprint(p['retained_intervals']),p['prediction'])
        if p['kind']!='conversation' or p['variant']!='combined':continue
        parent=parents[(p['source_id'],p['registration'])]
        if p['source_id'] not in uf:uf[p['source_id']]=utterance_features(e)
        ff=uf[p['source_id']];aa=attribute_sdi(e,p['prediction'],ff);bb=attribute_sdi(e,parent['prediction'],ff)
        for f,a,b in zip(ff,aa,bb):
            labels=['all','short_le_1s' if f['duration']<=1 else 'long_gt_1s',
                'overlap_boundary_le_300ms' if f['boundary_within_300ms'] else 'away_from_overlap_boundary',
                'energy_le_dev_q25' if f['relative_to_enrollment_db']<=edge else 'energy_gt_dev_q25',
                'overlap' if f['overlap_fraction']>0 else 'no_overlap']
            z={'seed':p['seed'],'registration':p['registration'],'subset':s['subset'],
                'source_id':p['source_id'],'utterance_id':f['utterance_id'],'reference_units':f['characters'],
                **{k:a[k] for k in ('substitutions','deletions','insertions')},
                **{'delta_'+k:a[k]-b[k] for k in ('substitutions','deletions','insertions')}}
            utterances.append(z)
            for label in labels:
                for part in ('evaluation',s['subset']):strata[(p['seed'],p['registration'],part,label)].append(z)
        if p['registration']!='same_session':continue
        key=(p['source_id'],p['registration'])
        if key not in cache_audio:cache_audio[key]=sf.read(ROOT/parent['audio'],dtype='float32')[0]
        original=cache_audio[key];output=sf.read(ROOT/p['audio'],dtype='float32')[0]
        stats=source_stats[p['source_id']]
        energy.append({'source_id':p['source_id'],'seed':p['seed'],'subset':s['subset'],
            'target_only_energy_retention':energy_retention(original,output,interval_subtract(stats['target'],stats['comp'])),
            'competitor_only_energy_retention':energy_retention(original,output,interval_subtract(stats['comp'],stats['target']))})
    out=[]
    for (seed,reg,part,label),rr in sorted(strata.items()):
        ref=sum(r['reference_units'] for r in rr)
        out.append({'seed':seed,'registration':reg,'partition':part,'stratum':label,'utterances':len(rr),'reference_units':ref,
            **{k:sum(r[k] for r in rr) for k in ('substitutions','deletions','insertions')},
            **{'delta_'+k+'_per_100_chars':100*sum(r['delta_'+k] for r in rr)/ref if ref else None for k in ('substitutions','deletions','insertions')}})
    write_csv(public/'failure_strata.csv',out);write_csv(public/'utterance_sdi.csv',utterances);write_csv(public/'routing_energy.csv',energy)
    disagreement=[]
    for variant in ('combined','window_only','segment_only'):
        vals=[v for k,v in decisions.items() if k[2]==variant]
        disagreement.append({'variant':variant,'tasks':len(vals),
            'interval_disagreement':sum(len({z[0] for z in v.values()})>1 for v in vals),
            'transcript_disagreement':sum(len({z[1] for z in v.values()})>1 for v in vals)})
    dump_json(public/'routing_disagreement.json',disagreement)
    groups=defaultdict(list);matched=[]
    for s in scored:
        if s['kind']!='conversation' or s['registration']!='same_session':continue
        z=source_stats[s['source_id']]
        for part in ('evaluation',s['subset']):
            for axis,label in [('sir',sir_bin(z['sir'],sir_edges)),('overlap',overlap_bin(z['overlap']))]:
                groups[(part,s['method'],axis,label)].append(s)
    write_csv(public/'sir_overlap_strata.csv',[{'partition':part,'method':method,'axis':axis,'stratum':label,**metrics(rr)} for (part,method,axis,label),rr in sorted(groups.items())])
    for method in sorted({r['method'] for r in scored}):
        same={r['source_id']:r for r in scored if r['method']==method and r['registration']=='same_session' and r['kind']=='conversation'}
        for reg in ('short_1s','cross_session','noisy_0db','wrong_speaker'):
            rr=[r for r in scored if r['method']==method and r['registration']==reg and r['kind']=='conversation']
            if not rr:continue
            a=metrics([same[r['source_id']] for r in rr]);b=metrics(rr)
            matched.append({'method':method,'registration':reg,'n':len(rr),'reference_units':b['reference_units'],
                'matched_same_session_cer':a['cer'],'registration_cer':b['cer'],'delta_cer':b['cer']-a['cer'],
                **{'delta_'+k:b[k]-a[k] for k in ('substitutions','deletions','insertions')}})
    write_csv(public/'matched_registration.csv',matched)
    dump_json(public/'diagnostic_protocol.json',dict(frozen_strata,
        energy_parent='Identical-gain frozen wesep_verify waveform. Exclusive target-only and competitor-only masks.',
        insertion_scope='Text-alignment anchoring. Empty target references remain in full-window metrics.',
        note='Strata can overlap. Multiple registrations share recordings.'))
    print('DIAGNOSTICS COMPLETE',len(energy),'energy tasks',len(utterances),'utterance records',flush=True)
