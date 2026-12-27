"""Fast aggregate summary for local ECAPA cosine transfer scores."""
from __future__ import annotations
import csv,json
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score,roc_curve
ROOT=Path(__file__).resolve().parents[2]
LOCAL=ROOT/'results/local/target_speaker_v1/stage7'
PUBLIC=ROOT/'results/public/target_speaker_v1/stage7'
THRESHOLD=.30; BOOT=20_000; SEED=20261228

def stats(records):
    pos=[r for r in records if r['label']=='same'];neg=[r for r in records if r['label']=='different'];ov=[r for r in records if r['label']=='overlap']
    out={'same_chunks':len(pos),'different_chunks':len(neg),'ambiguous_chunks':sum(r['label']=='ambiguous' for r in records),'overlap_chunks':len(ov)}
    if pos and neg:
        y=np.asarray([1]*len(pos)+[0]*len(neg));s=np.asarray([r['score'] for r in pos+neg]);auc=float(roc_auc_score(y,s));fpr,tpr,thresholds=roc_curve(y,s,drop_intermediate=False);fnr=1-tpr;ix=int(np.nanargmin(abs(fpr-fnr)))
        out.update(auroc=auc,eer_percent=100*float((fpr[ix]+fnr[ix])/2),eer_threshold=float(thresholds[ix]),
            far_at_0_30_percent=100*sum(r['score']>=THRESHOLD for r in neg)/len(neg),
            frr_at_0_30_percent=100*sum(r['score']<THRESHOLD for r in pos)/len(pos),
            same_accept_at_0_30_percent=100*sum(r['score']>=THRESHOLD for r in pos)/len(pos),
            different_reject_at_0_30_percent=100*sum(r['score']<THRESHOLD for r in neg)/len(neg))
    out['overlap_accept_at_0_30_percent']=100*sum(r['score']>=THRESHOLD for r in ov)/len(ov) if ov else None
    shortov=[r for r in ov if r['duration']<1]
    out['overlap_chunks_under_1s']=len(shortov)
    out['overlap_accept_under_1s_percent']=100*sum(r['score']>=THRESHOLD for r in shortov)/len(shortov) if shortov else None
    return out

def ci(records,which,seed):
    by={}
    for r in records:by.setdefault((r['split'],r['session']),[]).append(r)
    sessions=list(by)
    if not sessions:return None
    pos=np.asarray([sum(r['label']=='same' for r in by[s]) for s in sessions]);neg=np.asarray([sum(r['label']=='different' for r in by[s]) for s in sessions])
    pf=np.asarray([sum(r['label']=='same' and r['score']<THRESHOLD for r in by[s]) for s in sessions])
    na=np.asarray([sum(r['label']=='different' and r['score']>=THRESHOLD for r in by[s]) for s in sessions])
    rng=np.random.default_rng(seed);draws=np.empty(BOOT)
    for i in range(BOOT):
        ix=rng.integers(0,len(sessions),len(sessions))
        draws[i]=100*(pf[ix].sum()/pos[ix].sum() if which=='frr' else na[ix].sum()/neg[ix].sum())
    return [float(x) for x in np.quantile(draws,[.025,.975])]

def main():
    p=LOCAL/'raw_cosine_external_segment_scores.json';data=json.loads(p.read_text(encoding='utf-8'));records=data['records'];summaries=[]
    for split in ('eval1','eval2','Eval1+Eval2'):
      for condition in ('same_session','wrong_speaker','both'):
        rr=[r for r in records if (split=='Eval1+Eval2' or r['split']==split) and (condition=='both' or r['registration_condition']==condition)]
        for stratum,sub in [('all',rr),('under_1s',[r for r in rr if r['duration']<1]),('at_least_1s',[r for r in rr if r['duration']>=1])]:
          sm=stats(sub)
          if sm.get('same_chunks') and sm.get('different_chunks'):
            sm['far_session_bootstrap_95']=ci(sub,'far',SEED+len(summaries)*2)
            sm['frr_session_bootstrap_95']=ci(sub,'frr',SEED+len(summaries)*2+1)
          summaries.append({'split':split,'registration_condition':condition,'stratum':stratum,**sm})
    public={'analysis':'post-hoc transfer of the frozen ECAPA cosine cutoff to unseen Eval1 and Eval2 speaker pairs','threshold':THRESHOLD,
      'threshold_changed':False,'enrollment_duration_seconds':1.0,
      'positive_class':'raw-VAD island predominantly annotated as speech from enrolled speaker',
      'negative_class':'raw-VAD island predominantly annotated as speech from the other speaker',
      'overlap_class':'annotated speech from both occupants occupies at least 10% of labelled island time; reported separately from FAR/FRR',
      'clean_class_rule':{'minimum_label_coverage_of_island':.50,'speaker_purity_among_labelled_time':.80,'maximum_overlap_share_for_clean_class':.10},
      'ambiguous_islands_excluded_from_roc':True,'confidence_intervals':'20,000 session-cluster bootstrap replicates, percentile 95% intervals for FAR and FRR',
      'summary':summaries,'task_counts':data['tasks'],'public_aggregate_contains_no_audio_text_or_speaker_ids':True,
      'input_sha256':data['input_sha256'],'local_diagnostic_file':'results/local/target_speaker_v1/stage7/raw_cosine_external_segment_scores.json'}
    PUBLIC.mkdir(parents=True,exist_ok=True)
    (PUBLIC/'raw_cosine_external_transfer.json').write_text(json.dumps(public,indent=2)+'\n',encoding='utf-8')
    with (PUBLIC/'raw_cosine_external_transfer.csv').open('w',newline='',encoding='utf-8') as f:
      w=csv.DictWriter(f,fieldnames=list(summaries[0]));w.writeheader();w.writerows(summaries)
    print(json.dumps(summaries,indent=2))
if __name__=='__main__':main()
