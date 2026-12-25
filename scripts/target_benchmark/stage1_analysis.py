"""Build Stage-1 public analyses from frozen target-speaker benchmark caches."""
from __future__ import annotations
import argparse, csv, json, math, hashlib
from collections import defaultdict
from pathlib import Path
import sys
import numpy as np
import soundfile as sf

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.evaluate import normalize, edit_counts
from scripts.target_benchmark.protocol import dump_json, file_hash, fingerprint, load_json, merge_intervals, intersection_seconds

PUBLIC_REL='results/public/target_speaker_v1'

def write_csv(path, rows):
    path=Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text('', encoding='utf-8'); return
    fields=[]
    for row in rows:
        for k in row:
            if k not in fields: fields.append(k)
    with path.open('w', encoding='utf-8', newline='') as h:
        w=csv.DictWriter(h, fieldnames=fields, extrasaction='ignore'); w.writeheader(); w.writerows(rows)

def read_csv(path):
    with Path(path).open('r', encoding='utf-8-sig', newline='') as h: return list(csv.DictReader(h))

def rms_power(wave):
    x=np.asarray(wave, dtype=np.float64)
    return float(np.mean(x*x)) if len(x) else 0.0

def db10(value, floor=1e-12): return 10.0*math.log10(max(float(value), floor))

def interval_subtract(base, removed):
    result=[]
    for a,b in merge_intervals(base):
        pieces=[(a,b)]
        for c,d in merge_intervals(removed):
            next_p=[]
            for x,y in pieces:
                if d<=x or c>=y: next_p.append((x,y)); continue
                if x<c: next_p.append((x,min(c,y)))
                if d<y: next_p.append((max(d,x),y))
            pieces=next_p
        result.extend([[x,y] for x,y in pieces if y>x])
    return result

def mask_indices(length, rate, intervals):
    mask=np.zeros(length, dtype=bool)
    for a,b in merge_intervals(intervals):
        i=max(0,int(round(a*rate))); j=min(length,int(round(b*rate)))
        if j>i: mask[i:j]=True
    return mask

def si_sdr(reference, estimate):
    s=np.asarray(reference,dtype=np.float64); x=np.asarray(estimate,dtype=np.float64)
    n=min(len(s),len(x)); s=s[:n]-np.mean(s[:n]); x=x[:n]-np.mean(x[:n])
    denom=float(np.dot(s,s))
    if denom<1e-14: return None
    target=(float(np.dot(x,s))/denom)*s
    noise=x-target
    return db10(np.dot(target,target)/max(np.dot(noise,noise),1e-14))

def sdr(reference, estimate):
    s=np.asarray(reference,dtype=np.float64); x=np.asarray(estimate,dtype=np.float64)
    n=min(len(s),len(x)); s=s[:n]; x=x[:n]
    power=np.dot(s,s)
    return db10(power/max(np.dot(x-s,x-s),1e-14)) if power>1e-14 else None

def segmental_snr(reference, estimate, rate=16000, frame_seconds=1.0):
    s=np.asarray(reference,dtype=np.float64); x=np.asarray(estimate,dtype=np.float64)
    n=min(len(s),len(x)); s=s[:n]; x=x[:n]
    frame=max(1,int(rate*frame_seconds)); vals=[]
    for i in range(0,n,frame):
        a=s[i:i+frame]; b=x[i:i+frame]
        if len(a)<frame//2: continue
        p=float(np.mean(a*a))
        if p<1e-10: continue
        vals.append(float(np.clip(db10(p/max(np.mean((a-b)**2),1e-14)), -20.0, 40.0)))
    return float(np.mean(vals)) if vals else None

def source_sir(wave, target_intervals, competitor_intervals, rate=16000):
    target_only=interval_subtract(target_intervals, competitor_intervals)
    comp_only=interval_subtract(competitor_intervals, target_intervals)
    tm=mask_indices(len(wave),rate,target_only); cm=mask_indices(len(wave),rate,comp_only)
    tp=rms_power(wave[tm]); cp=rms_power(wave[cm])
    if tp<1e-12 or cp<1e-12: return None
    return db10(tp/cp)

def task_energy_metrics(raw, estimate, example, rate=16000):
    target=[(x['start'],x['end']) for x in example['intervals'] if x['speaker']==example['target_speaker']]
    comp=[(x['start'],x['end']) for x in example['intervals'] if x['speaker']!=example['target_speaker']]
    n=min(len(raw),len(estimate)); raw=raw[:n]; estimate=estimate[:n]
    tm=mask_indices(n,rate,target); cm=mask_indices(n,rate,comp)
    tp=rms_power(raw[tm]); ep=rms_power(estimate[tm]); cp=rms_power(raw[cm]); ec=rms_power(estimate[cm])
    return {
        'sir_proxy_db': source_sir(raw,target,comp,rate),
        'target_energy_change_db': db10(ep/max(tp,1e-12)),
        'target_energy_retention_ratio': ep/max(tp,1e-12),
        'competitor_suppression_db': db10(cp/max(ec,1e-12)),
        'competitor_energy_retention_ratio': ec/max(cp,1e-12),
        'target_activity_seconds': sum(max(0,b-a) for a,b in merge_intervals(target)),
        'competitor_activity_seconds': sum(max(0,b-a) for a,b in merge_intervals(comp)),
        'overlap_fraction_time': (sum(max(0,min(b,d)-max(a,c)) for a,b in merge_intervals(target) for c,d in merge_intervals(comp)) / max(sum(max(0,b-a) for a,b in merge_intervals(target)),1e-12)),
    }

def eval_subset(example):
    if example['split']=='development': return 'development'
    return 'eval1' if example['target_speaker'] in {'P0181','P0182'} else 'eval2'

def load_context(config):
    data=ROOT/config['data_dir']; local=ROOT/config['results_dir']; public=ROOT/config['public_dir']
    examples={x['id']:x for x in load_json(data/'examples.json')}
    tasks=load_json(local/'tasks.json'); preds=load_json(local/'predictions.json')
    per={x['id']:x for x in read_csv(public/'per_task_metrics.csv')}
    metrics=read_csv(public/'utterance_metrics.csv')
    return config,examples,tasks,preds,per,metrics,public

def build_manifests(config,examples,public):
    rows=[]
    for x in examples.values():
        rows.append({'source_id':x['id'],'split':x['split'],'eval_subset':eval_subset(x),'session':x['session'],
                     'target_speaker':x['target_speaker'],'kind':x['kind'],'duration':x['duration'],
                     'audio':x['audio'],'nearfield':x['nearfield']})
    rows.sort(key=lambda r:(r['eval_subset'],r['session'],r['source_id']))
    write_csv(public/'stage1_split_manifest.csv',rows)
    for name in ('eval1','eval2'):
        write_csv(public/f'stage1_{name}_manifest.csv',[r for r in rows if r['eval_subset']==name])
    return rows

def freeze_protocol(config,examples,public,rows):
    thresholds=load_json(public/'thresholds.json'); protocol=load_json(ROOT/config['data_dir']/'protocol.json')
    eval1=sorted({x['session'] for x in examples.values() if eval_subset(x)=='eval1'})
    eval2=sorted({x['session'] for x in examples.values() if eval_subset(x)=='eval2'})
    value={'version':'target_speaker_stage1', 'base_version':config['version'],
           'config_sha256':fingerprint(config),'data_protocol_sha256':file_hash(ROOT/config['data_dir']/'protocol.json'),
           'thresholds_sha256':file_hash(public/'thresholds.json'),'manifest_sha256':fingerprint(rows),
           'development':{'speakers':['P0247','P0248'],'sessions':sorted({x['session'] for x in examples.values() if x['split']=='development'})},
           'evaluation':{'eval1':{'speakers':['P0181','P0182'],'sessions':eval1,'examples':sum(eval_subset(x)=='eval1' for x in examples.values())},
                         'eval2':{'speakers':['P0111','P0112'],'sessions':eval2,'examples':sum(eval_subset(x)=='eval2' for x in examples.values())}},
           'registration_policy':protocol['registration_policy'],'sampling_policy':protocol['sampling_policy'],
           'frozen_thresholds':{k:v['selected'] for k,v in thresholds['methods'].items()},
           'threshold_selection':'development positive-class F1 with candidate grid frozen before evaluation scoring',
           'metrics_policy':{'si_sdr':'zero-mean scale-invariant SDR against target nearfield proxy',
                             'sdr':'unscaled waveform SDR against target nearfield proxy',
                             'segmental_snr':'1-second frames, target-active frames only, clipped to [-20,40] dB',
                             'energy':'label-conditioned far-field waveform power, target and competitor exclusive regions',
                             'sir_proxy':'far-field power ratio on target-only and competitor-only labeled regions, used for strata'},
           'known_limitations':['Nearfield recordings are reference proxies and may contain crosstalk.',
                               'SIR proxy is label-conditioned far-field energy and is not a calibrated physical source SIR.',
                               'Eval1 and Eval2 are independent speaker-pair subsets within AISHELL-5 Dev, not official AISHELL-5 split names.']}
    dump_json(public/'stage1_frozen_protocol.json',value)
    return value

def audio_quality(config,examples,tasks,per,public):
    by_task={(x['source_id'],x['registration'],x['method']):x for x in tasks}
    rows=[]
    methods=['raw','vad','speaker_gate','target_vad','wesep','wesep_verify','nearfield','oracle_activity']
    for x in examples.values():
        if x['kind']!='conversation': continue
        for method in methods:
            task=by_task.get((x['id'],'same_session',method))
            if not task: continue
            raw,rate=sf.read(ROOT/x['audio'],dtype='float32'); ref,_=sf.read(ROOT/x['nearfield'],dtype='float32')
            est,_=sf.read(ROOT/task['audio'],dtype='float32')
            n=min(len(raw),len(ref),len(est)); raw=raw[:n]; ref=ref[:n]; est=est[:n]
            e=task_energy_metrics(raw,est,x,rate)
            rows.append({'source_id':x['id'],'eval_subset':eval_subset(x),'split':x['split'],'session':x['session'],'target_speaker':x['target_speaker'],
                         'method':method,'duration':x['duration'],'si_sdr_db':si_sdr(ref,est),'sdr_db':sdr(ref,est),
                         'segmental_snr_db':segmental_snr(ref,est,rate),**e,
                         'target_activity_retained_fraction':float(per[task['id']]['target_activity_retained_fraction'] or 0.0),
                         'competitor_activity_time_retained_fraction':float(per[task['id']]['competitor_activity_time_retained_fraction'] or 0.0)})
    write_csv(public/'stage1_audio_quality.csv',rows)
    return rows

def sir_bin(v, dev_edges):
    if v is None: return 'unavailable'
    if v<=dev_edges[0]: return f'le_p{dev_edges[0]:.2f}'
    if v<=dev_edges[1]: return f'p{dev_edges[0]:.2f}_p{dev_edges[1]:.2f}'
    if v<=dev_edges[2]: return f'p{dev_edges[1]:.2f}_p{dev_edges[2]:.2f}'
    return f'gt_p{dev_edges[2]:.2f}'

def overlap_bin(v):
    if v<=0: return 'zero'
    if v<=.25: return 'gt0_le25'
    if v<=.5: return 'gt25_le50'
    return 'gt50'

def strata(config,examples,per,quality,metrics,public):
    qdev=sorted([float(x['sir_proxy_db']) for x in quality if x['split']=='development' and x['sir_proxy_db'] not in ('',None) and x['method']=='raw'])
    edges=[float(np.percentile(qdev,p)) for p in (10,50,90)] if qdev else [-5,0,5]
    qby={x['source_id']:x for x in quality if x['method']=='raw'}
    metric_by=defaultdict(lambda: defaultdict(list))
    for x in per.values():
        if x['kind']!='conversation' or x['registration']!='same_session': continue
        source=x['source_id']; q=qby.get(source)
        if not q: continue
        metric_by[(x['method'],'sir',sir_bin(float(q['sir_proxy_db']) if q['sir_proxy_db'] not in ('',None) else None,edges))]['rows'].append(x)
        metric_by[(x['method'],'overlap',overlap_bin(float(q['overlap_fraction_time']) if q['overlap_fraction_time'] not in ('',None) else 0.0))]['rows'].append(x)
    rows=[]
    for (method,axis,bin_name),item in sorted(metric_by.items()):
        vals=item['rows']; refs=sum(int(float(x['reference_units'])) for x in vals); errs=sum(int(float(x['errors'])) for x in vals)
        rows.append({'method':method,'axis':axis,'stratum':bin_name,'n':len(vals),'reference_units':refs,'errors':errs,
                     'substitutions':sum(int(float(x['substitutions'])) for x in vals),'deletions':sum(int(float(x['deletions'])) for x in vals),
                     'insertions':sum(int(float(x['insertions'])) for x in vals),'cer':errs/refs if refs else None,
                     'eval1_n':sum(x['split']=='evaluation' and qby[x['source_id']]['eval_subset']=='eval1' for x in vals),
                     'eval2_n':sum(x['split']=='evaluation' and qby[x['source_id']]['eval_subset']=='eval2' for x in vals)})
    write_csv(public/'stage1_sir_overlap_strata.csv',rows)
    dump_json(public/'stage1_strata_protocol.json',{'sir_edges_dev_p10_p50_p90':edges,'sir_definition':'far-field target-only/competitor-only power ratio','overlap_bins':['zero','gt0_le25','gt25_le50','gt50']})
    return rows,edges

def bootstrap_sensitivity(per,public):
    rng_seeds=[42,43,44,45,46]; rows=[]
    methods=['vad','speaker_gate','target_vad','wesep','wesep_verify','nearfield','oracle_activity']
    for subset in ('eval1','eval2','evaluation'):
        ids=[]
        for x in per.values():
            if x['kind']=='conversation' and x['registration']=='same_session' and x['method']=='raw':
                if subset=='evaluation' or x['source_id'].split('_')[0][1:] in []: pass
        # derive speaker-pair subset from speaker field
        base=[x for x in per.values() if x['kind']=='conversation' and x['registration']=='same_session' and x['method']=='raw']
        if subset=='eval1': base=[x for x in base if x['split']=='evaluation' and x['speaker'] in ('P0181','P0182')]
        elif subset=='eval2': base=[x for x in base if x['split']=='evaluation' and x['speaker'] in ('P0111','P0112')]
        else: base=[x for x in base if x['split']=='evaluation']
        ids=[x['source_id'] for x in base]; groups=defaultdict(list)
        for x in base: groups[x['session']].append(x)
        for method in methods:
            cand={x['source_id']:x for x in per.values() if x['method']==method and x['registration']=='same_session' and x['kind']=='conversation'}
            if any(i not in cand for i in ids): continue
            diffs=[]
            values=[]
            for session,items in groups.items():
                b=sum(int(float(x['errors'])) for x in items); c=sum(int(float(cand[x['source_id']]['errors'])) for x in items); r=sum(int(float(x['reference_units'])) for x in items)
                values.append((b,c,r))
            vals=np.asarray(values,dtype=float); point=(vals[:,1].sum()-vals[:,0].sum())/vals[:,2].sum()
            for seed in rng_seeds:
                rg=np.random.default_rng(seed); idx=rg.integers(0,len(vals),size=(2000,len(vals))); sums=vals[idx].sum(axis=1); d=(sums[:,1]-sums[:,0])/sums[:,2]
                rows.append({'subset':subset,'candidate':method,'seed':seed,'clusters':len(vals),'point_difference_cer':point,
                             'ci95_low':float(np.percentile(d,2.5)),'ci95_high':float(np.percentile(d,97.5)),
                             'bootstrap_mean':float(np.mean(d)),'bootstrap_std':float(np.std(d,ddof=1))})
    write_csv(public/'stage1_bootstrap_sensitivity.csv',rows)
    return rows

def timing_table(public):
    report=load_json(public/'timing_summary.json'); rows=[]
    for x in report['methods']:
        rows.append({'method':x['method'],'n':x['n'],'latency_p50_seconds':x['latency_p50_seconds'],'latency_p95_seconds':x['latency_p95_seconds'],
                     'aggregate_rtf':x['aggregate_rtf'],'mean_frontend_seconds':x['mean_frontend_seconds'],
                     'peak_allocated_gib':x['peak_allocated_bytes']/2**30,'peak_reserved_gib':max((r['peak_reserved_bytes'] for r in report['records'] if r['method']==x['method']),default=0)/2**30})
    write_csv(public/'stage1_timing_memory.csv',rows)
    return rows

def route_metrics(preds, per, public):
    # Full-window routing and segment-mask candidate use frozen target_vad activity and cached texts.
    p={(x['source_id'],x['registration'],x['method']):x for x in preds}
    candidates=[]
    for x in per.values():
        if x['kind']!='conversation' or x['registration']!='same_session' or x['method']!='target_vad': continue
        key=(x['source_id'],'same_session','target_vad'); wv=p.get((x['source_id'],'same_session','wesep_verify')); w=p.get((x['source_id'],'same_session','wesep'))
        if not wv or not w: continue
        # Deployment-available predicted duration only.
        activity=sum(b-a for a,b in merge_intervals(p[key]['retained_intervals']))
        candidates.append({'source_id':x['source_id'],'split':x['split'],'subset':'eval1' if x['speaker'] in ('P0181','P0182') else ('eval2' if x['speaker'] in ('P0111','P0112') else 'development'),
                           'reference':x['reference_units'],'activity':activity,'wv':wv['prediction'],'w':w['prediction'],'tv':p[(x['source_id'],'same_session','target_vad')]['prediction'],
                           'kind':x['kind'],'speaker':x['speaker']})
    def score(rows, name, chooser, split_label=None):
        counts={'errors':0,'substitutions':0,'deletions':0,'insertions':0,'reference_units':0,'n':len(rows)}; texts=[]
        for r in rows:
            text=chooser(r); ref=next(x['reference'] for x in preds if x['source_id']==r['source_id'] and x['method']=='target_vad' and x['registration']=='same_session')
            c=edit_counts(list(normalize(ref).replace(' ','')),list(normalize(text).replace(' ','')))
            for k in ('errors','substitutions','deletions','insertions','reference_units'): counts[k]+=c[k]
            texts.append((r,text))
        counts['cer']=counts['errors']/counts['reference_units'] if counts['reference_units'] else None
        return {'route':name,'split':split_label,**counts}
    dev=[x for x in candidates if x['split']=='development']; ev=[x for x in candidates if x['split']=='evaluation']
    # Frozen full-window threshold. Segment candidate is the existing 2-sec target_vad mask transcript.
    rows=[]
    for split,values in [('development',dev),('evaluation',ev)]:
        rows += [score(values,'full_window_wesep_verify',lambda r: r['wv'] if r['activity']>=.1 else '',split),
                 score(values,'segment_mask_target_vad',lambda r: r['tv'] if r['activity']>=.1 else '',split)]
    # Select uncertainty margin on development, then freeze it.
    margins=[0.0,.05,.1,.2,.3,.5]
    trials=[]
    for m in margins:
        r=score(dev,f'fallback_margin_{m:g}',lambda z: '' if z['activity']<.1-m else (z['w'] if z['activity']<.1+m else z['wv']),'development')
        trials.append((r['cer'],m,r))
    selected=min(trials,key=lambda z:(z[0],z[1]))[1]
    for split,values in [('development',dev),('evaluation',ev)]:
        rows.append(score(values,f'uncertain_fallback_margin_{selected:g}',lambda z: '' if z['activity']<.1-selected else (z['w'] if z['activity']<.1+selected else z['wv']),split))
    write_csv(public/'stage1_gate_routes.csv',rows)
    dump_json(public/'stage1_gate_route_protocol.json',{'full_window_threshold_seconds':.1,'segment_candidate':'cached target_vad transcript after 2-second/0.5-second sliding target activity mask','uncertain_fallback_candidates_seconds':margins,'selected_margin_seconds':selected,'selection':'development conversation CER','activity_source':'union duration of predicted target_vad retained_intervals','correction':'Withdraws earlier label-dependent duration reconstruction and its 60.86% evaluation CER.'})
    return rows

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--config',type=Path,default=ROOT/'configs/target_speaker_v1.json'); args=ap.parse_args()
    config=load_json(args.config); config,examples,tasks,preds,per_rows,utterance,public=load_context(config)
    per=per_rows
    rows=build_manifests(config,examples,public); freeze_protocol(config,examples,public,rows)
    quality=audio_quality(config,examples,tasks,per,public); strata(config,examples,per,quality,utterance,public)
    bootstrap_sensitivity(per,public); timing_table(public); route_metrics(preds,per,public)
    print('STAGE1 ANALYSIS COMPLETE',len(quality),'audio rows')
if __name__=='__main__': main()
