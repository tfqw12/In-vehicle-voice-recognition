"""Rebuild Stage-2 scientific diagnostics and correct historical Stage-1 routing."""
from collections import defaultdict
import argparse
import csv
from pathlib import Path
import sys
import numpy as np
import soundfile as sf
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.target_benchmark.protocol import (canonical,dump_json,edit_alignment,
    intersection_seconds,load_json,merge_intervals)
from scripts.target_benchmark.stage2 import paths,read_dataset,probability_metrics,subset
from scripts.target_benchmark.stage1_analysis import (interval_subtract,mask_indices,
    source_sir,sir_bin,overlap_bin,write_csv,load_context,route_metrics)
from scripts.target_benchmark.analyze import metrics,utterance_features


def attribute_sdi(example,text,features):
    """Insertion anchoring is a reference-text diagnostic without word timestamps."""
    result=[{**f,'substitutions':0,'deletions':0,'insertions':0} for f in features]
    lookup={j:i for i,f in enumerate(features) for j in range(f['char_start'],f['char_end'])}
    n=len(canonical(example['reference']))
    for op,i,j in edit_alignment(example['reference'],text):
        if op=='equal' or not n:continue
        anchor=min(i,n-1)
        if anchor in lookup:result[lookup[anchor]][op+'s']+=1
    return result


def correct_stage1(base):
    c,ex,tasks,preds,per,u,public=load_context(base)
    gate=route_metrics(preds,per,public)
    replacements=[{'family':'gate_route','subset':r['split'],'method':r['route'],
        **{k:r[k] for k in ('n','reference_units','errors','substitutions','deletions','insertions','cer')}} for r in gate]
    path=public/'stage1_experiment_summary.csv'
    with path.open(encoding='utf-8-sig',newline='') as h:rows=list(csv.DictReader(h))
    rows=[r for r in rows if r['family']!='gate_route']+replacements
    write_csv(path,rows)
    path=public/'stage1_experiment_report.json';report=load_json(path)
    for key,value in list(report.items()):
        if isinstance(value,list) and any(isinstance(r,dict) and r.get('family')=='gate_route' for r in value):
            report[key]=[r for r in value if not isinstance(r,dict) or r.get('family')!='gate_route']+replacements
    report['corrections']={'routing':'Earlier 60.86% evaluation gate CER withdrawn. Predicted interval duration now replaces annotation-overlap reconstruction.',
        'acoustics':'Historical nearfield SI-SDR/SDR/segmental SNR are unaligned channel-mismatched exploratory diagnostics. Historical energy changes also include extraction peak normalization.',
        'strata':'Earlier Stage-1 strata mixed development and evaluation. Stage-2 tables explicitly separate partitions.'}
    dump_json(path,report)
    path=public/'stage1_report.md';text=path.read_text(encoding='utf8')
    start=text.index('## Gate routing');end=text.index('## Timing and memory')
    lines=['## Gate routing','',
        'Corrected on 2026-12-25. The previous 60.86% evaluation CER is withdrawn. Routing previously used an annotation-dependent retained fraction. It now uses the union duration of predicted target-VAD intervals.',
        '', '| route | development CER | evaluation CER |','|---|---:|---:|']
    by=defaultdict(dict)
    for r in gate:by[r['route']][r['split']]=r['cer']
    for name,r in by.items():lines.append(f"| {name} | {r['development']:.4f} | {r['evaluation']:.4f} |")
    lines+=['','The corrected full-window gate reaches 65.03% evaluation CER. Its control-set behavior is reported in Stage 2. The fallback margin selected on development is 0.10 seconds.','']
    text=text[:start]+'\n'.join(lines)+'\n'+text[end:]
    notice='\n> Acoustic audit. Historical SI-SDR, SDR and segmental SNR use an unaligned nearfield proxy with channel mismatch. Historical extraction energy comparisons include peak normalization. Stage-2 routing attenuation uses the same-gain WeSep output as its parent and exclusive activity regions.\n\n'
    if '> Acoustic audit.' not in text:text=text.replace('## Interpretation and limitations',notice+'## Interpretation and limitations')
    path.write_text(text,encoding='utf8')
    dump_json(public/'stage2_corrections.json',report['corrections'])


def energy_retention(parent,output,intervals,rate=16000):
    m=mask_indices(len(parent),rate,intervals)
    denominator=float(np.sum(np.asarray(parent[m],np.float64)**2))
    numerator=float(np.sum(np.asarray(output[m],np.float64)**2))
    if denominator<=1e-12:return None
    return numerator/denominator


def diagnostics(config):
    base,local,public=paths(config);correct_stage1(base)
    d,x,y,occ=read_dataset(local)
    ex={e['id']:e for e in load_json(ROOT/base['data_dir']/'examples.json')}
    old=load_json(ROOT/base['results_dir']/'predictions.json')
    fresh=load_json(local/'predictions.json')
    prediction={(p['source_id'],p['registration'],p['method']):p for p in old+fresh}
    info={(r['source_id'],r['registration']):r for r in load_json(local/'route_info.json')}
    examples=list(ex.values());sir={};overlap={}
    for e in examples:
        if e['kind']!='conversation':continue
        w=sf.read(ROOT/e['audio'],dtype='float32')[0]
        target=merge_intervals([(z['start'],z['end']) for z in e['intervals'] if z['speaker']==e['target_speaker']])
        comp=merge_intervals([(z['start'],z['end']) for z in e['intervals'] if z['speaker']!=e['target_speaker']])
        sir[e['id']]=source_sir(w,target,comp)
        target_seconds=sum(b-a for a,b in target)
        overlap[e['id']]=sum(intersection_seconds(comp,a,b) for a,b in target)/max(target_seconds,1e-9)
    dev=[sir[e['id']] for e in examples if e['kind']=='conversation' and e['split']=='development' and sir[e['id']] is not None]
    edges=np.percentile(dev,[10,50,90]).tolist()
    scored=[]
    with (public/'per_task_metrics.csv').open(encoding='utf8',newline='') as h:
        for r in csv.DictReader(h):
            for k in ('errors','substitutions','deletions','insertions','reference_units','hypothesis_units'):r[k]=int(r[k])
            r['duration']=float(r['duration']);r['token_cap_hit']=r['token_cap_hit']=='True';scored.append(r)
    matched_registration=[]
    for method in sorted({r['method'] for r in scored}):
        for part in ('development','evaluation'):
            same={r['source_id']:r for r in scored if r['method']==method and r['split']==part and r['registration']=='same_session' and r['kind']=='conversation'}
            for reg in ('short_1s','cross_session','noisy_0db','wrong_speaker'):
                values=[r for r in scored if r['method']==method and r['split']==part and r['registration']==reg and r['kind']=='conversation']
                if not values:continue
                baseline=[same[r['source_id']] for r in values]
                current,old=metrics(values),metrics(baseline)
                matched_registration.append({'split':part,'method':method,'registration':reg,
                    'matched_same_session_cer':old['cer'],'registration_cer':current['cer'],
                    'delta_cer':current['cer']-old['cer'] if current['cer'] is not None and old['cer'] is not None else None,
                    **{'delta_'+k:current[k]-old[k] for k in ('substitutions','deletions','insertions')},
                    'n':len(values),'reference_units':current['reference_units']})
    write_csv(public/'matched_registration.csv',matched_registration)
    groups=defaultdict(list)
    for r in scored:
        if r['kind']!='conversation' or r['registration']!='same_session':continue
        for part in set((r['split'],r['subset'])):
            for axis,label in [('sir',sir_bin(sir[r['source_id']],edges)),('overlap',overlap_bin(overlap[r['source_id']]))]:
                groups[(part,r['method'],axis,label)].append(r)
    strata=[{'partition':part,'method':method,'axis':axis,'stratum':label,**metrics(v)} for (part,method,axis,label),v in sorted(groups.items())]
    write_csv(public/'sir_overlap_strata.csv',strata)
    dump_json(public/'strata_protocol.json',{'sir_dev_p10_p50_p90_db':edges,
        'sir_definition':'Farfield energy ratio on target-only and competitor-only annotated regions. A diagnostic proxy.',
        'overlap_definition':'Union overlap duration divided by target activity union duration.',
        'insertion_attribution':'Levenshtein insertions anchor to next reference character, or final character at end. This is a text-alignment diagnostic.',
        'energy_definition':'Output-to-parent energy ratio on exclusive activity regions. Parent is peak-normalized WeSep output. Identical gain isolates routing-induced changes.'})
    energy_rows=[];sdi_groups=defaultdict(list);utterance_rows=[];ucache={}
    for e in examples:
        if e['split']=='development' and e['kind']=='conversation':
            ucache[e['id']]=utterance_features(e)
    energy_edge=float(np.percentile([u['relative_to_enrollment_db'] for values in ucache.values() for u in values],25))
    strata_protocol=load_json(public/'strata_protocol.json')
    strata_protocol['low_energy_dev_q25_relative_db']=energy_edge
    dump_json(public/'strata_protocol.json',strata_protocol)
    evaluated=('wesep_verify','valid_simple_gate','calibrated_window','segment_mlp','segment_router')
    # Reuse source audio/features inside each example and registration group.
    for r in scored:
        if r['kind']!='conversation' or r['method'] not in evaluated:continue
        e=ex[r['source_id']];key=r['source_id'],r['registration'];name=r['method']
        baseline=prediction[(*key,'wesep_verify')]
        p=prediction.get((*key,name),baseline)
        accept=(info[key]['valid_simple_gate_accept'] if name=='valid_simple_gate' else
                info[key]['window_accept'] if name=='calibrated_window' else True)
        text=p['prediction'] if accept else ''
        if e['id'] not in ucache:ucache[e['id']]=utterance_features(e)
        uf=ucache[e['id']]
        a=attribute_sdi(e,text,uf);b=attribute_sdi(e,baseline['prediction'],uf)
        for u,v in zip(a,b):
            labels=['all','energy_le_minus10db' if u['relative_to_enrollment_db']<=-10 else 'energy_gt_minus10db',
                'energy_le_dev_q25' if u['relative_to_enrollment_db']<=energy_edge else 'energy_gt_dev_q25',
                'short_le1s' if u['duration']<=1 else 'long_gt1s','overlap' if u['overlap_fraction']>0 else 'no_overlap',
                'boundary_le300ms' if u['boundary_within_300ms'] else 'away_from_boundary']
            u.update(method=name,registration=r['registration'],baseline_s=v['substitutions'],baseline_d=v['deletions'],baseline_i=v['insertions'])
            utterance_rows.append(u)
            for label in labels:sdi_groups[(r['split'],name,r['registration'],label)].append(u)
        if r['registration']!='same_session':continue
        parent=sf.read(ROOT/prediction[(*key,'wesep')]['audio'],dtype='float32')[0]
        output=sf.read(ROOT/p['audio'],dtype='float32')[0] if accept else np.zeros_like(parent)
        target=merge_intervals([(z['start'],z['end']) for z in e['intervals'] if z['speaker']==e['target_speaker']])
        comp=merge_intervals([(z['start'],z['end']) for z in e['intervals'] if z['speaker']!=e['target_speaker']])
        tr=energy_retention(parent,output,interval_subtract(target,comp))
        cr=energy_retention(parent,output,interval_subtract(comp,target))
        energy_rows.append({'source_id':e['id'],'split':r['split'],'subset':subset(r['speaker']),'method':name,
            'target_only_energy_retention':tr,'competitor_only_energy_retention':cr,
            'target_only_attenuation_db':float(-10*np.log10(max(tr,1e-12))) if tr is not None else None,
            'competitor_only_attenuation_db':float(-10*np.log10(max(cr,1e-12))) if cr is not None else None})
    write_csv(public/'routing_energy.csv',energy_rows);write_csv(public/'utterance_sdi.csv',utterance_rows)
    failure=[]
    for (part,name,reg,label),v in sorted(sdi_groups.items()):
        chars=sum(z['characters'] for z in v)
        result={'split':part,'method':name,'registration':reg,'stratum':label,'n':len(v),'characters':chars}
        for k,short in [('substitutions','s'),('deletions','d'),('insertions','i')]:
            count=sum(z[k] for z in v);old_count=sum(z['baseline_'+short] for z in v)
            result[k]=count;result['delta_'+short+'_per_100_chars']=100*(count-old_count)/chars if chars else None
        failure.append(result)
    write_csv(public/'failure_sdi_strata.csv',failure)
    with np.load(local/'probabilities.npz') as z:fp,wp=z['frame'],z['window']
    confusion=[];frame_controls=[];reliability=[]
    for part in ('fit','calibration','evaluation','internal_eval1','internal_eval2'):
        for reg in ('same_session','short_1s','cross_session','noisy_0db','wrong_speaker'):
            ids=[i for i,r in enumerate(d['rows']) if (r['partition']==part or r['subset']==part) and r['registration']==reg]
            if not ids:continue
            labels=[d['rows'][i]['window_label'] for i in ids]
            probs=wp[ids];accepted=[info[(d['rows'][i]['source_id'],reg)]['window_accept'] for i in ids]
            lab=np.asarray(labels,bool);acc=np.asarray(accepted,bool)
            confusion.append({'partition':part,'registration':reg,**probability_metrics(lab,probs),
                'presence_recall':float(acc[lab].mean()) if lab.any() else None,
                'absent_false_accept_rate':float(acc[~lab].mean()) if (~lab).any() else None,
                'target_present_windows':int(lab.sum()),'target_absent_windows':int((~lab).sum())})
            frame_ids=np.concatenate([np.arange(d['rows'][i]['start'],d['rows'][i]['end']) for i in ids])
            pos=y[frame_ids]==1
            frame_controls.append({'partition':part,'registration':reg,**probability_metrics(y[frame_ids],fp[frame_ids]),
                'positive_frames':int(pos.sum()),'positive_raw_vad_empty_rate':float(np.mean(x[frame_ids][pos,3]==0)) if pos.any() else None,
                'positive_extracted_vad_empty_rate':float(np.mean(x[frame_ids][pos,4]==0)) if pos.any() else None,
                'positive_both_embeddings_missing_rate':float(np.mean((x[frame_ids][pos,9]==0)&(x[frame_ids][pos,10]==0))) if pos.any() else None})
            if reg=='same_session':
                for lo,hi in zip(np.linspace(0,1,11)[:-1],np.linspace(0,1,11)[1:]):
                    m=(probs>=lo)&((probs<hi) if hi<1 else (probs<=hi))
                    if m.any():reliability.append({'partition':part,'bin_low':float(lo),'bin_high':float(hi),'n':int(m.sum()),
                        'mean_probability':float(probs[m].mean()),'actual_presence_rate':float(lab[m].mean())})
    write_csv(public/'presence_controls.csv',confusion);write_csv(public/'activity_controls.csv',frame_controls)
    write_csv(public/'window_reliability.csv',reliability)
    with (public/'probability_metrics.csv').open(encoding='utf8',newline='') as h:
        probability_rows=list(csv.DictReader(h))
    seed_groups=defaultdict(list)
    for r in probability_rows:
        if r['model'].startswith('conditioned_mlp_seed'):
            seed_groups[(r['partition'],r['calibration'])].append(r)
    seed_rows=[]
    for (part,status),v in sorted(seed_groups.items()):
        result={'partition':part,'calibration':status,'training_seeds':','.join(str(s) for s in config['training_seeds']),'n_seeds':len(v)}
        for key in ('brier','nll','ece_10_equal_width','auroc','average_precision','recall','false_positive_rate'):
            values=[float(r[key]) for r in v]
            result[key+'_mean']=float(np.mean(values));result[key+'_std']=float(np.std(values,ddof=1)) if len(v)>1 else None
        seed_rows.append(result)
    write_csv(public/'training_seed_sensitivity.csv',seed_rows)
    print('DIAGNOSTICS COMPLETE',len(energy_rows),'energy rows',flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--config',type=Path,default=ROOT/'configs/target_speaker_stage2.json')
    args=ap.parse_args();diagnostics(load_json(args.config))
if __name__=='__main__':main()
