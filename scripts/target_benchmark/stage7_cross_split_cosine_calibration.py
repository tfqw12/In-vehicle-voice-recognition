"""Post-hoc Eval1-to-Eval2 calibration transfer for frozen ECAPA cosine scores.

Only aggregate metrics are written to the public directory. Eval2 is used for
retrospective transfer evaluation and does not change any frozen route or cutoff.
"""
from __future__ import annotations
import csv, hashlib, json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
SRC=ROOT/'results/local/target_speaker_v1/stage7/raw_cosine_external_segment_scores.json'
OUT=ROOT/'results/public/target_speaker_v1/stage7'
REPS=20_000
SEED=20261229
EPS=1e-7

def sigmoid(z):
    z=np.clip(np.asarray(z,float),-40,40)
    return 1/(1+np.exp(-z))

def fit_platt(x,y):
    x=np.asarray(x,float); y=np.asarray(y,float)
    X=np.column_stack([x,np.ones_like(x)])
    beta=np.zeros(2,float)
    for _ in range(100):
        p=sigmoid(X@beta)
        grad=X.T@(p-y)
        w=np.maximum(p*(1-p),1e-8)
        h=(X.T*w)@X+1e-10*np.eye(2)
        step=np.linalg.solve(h,grad)
        beta-=step
        if np.max(np.abs(step))<1e-10: break
    return beta

def fit_isotonic(x,y):
    x=np.asarray(x,float);y=np.asarray(y,float)
    order=np.argsort(x,kind='mergesort');xs=x[order];ys=y[order]
    ux,starts,counts=np.unique(xs,return_index=True,return_counts=True)
    sums=np.add.reduceat(ys,starts)
    # PAVA blocks carry [start index, end index, successes, weight].
    blocks=[]
    for i,(su,ct) in enumerate(zip(sums,counts)):
        blocks.append([i,i+1,float(su),int(ct)])
        while len(blocks)>1 and blocks[-2][2]/blocks[-2][3] > blocks[-1][2]/blocks[-1][3]:
            b=blocks.pop();a=blocks.pop();blocks.append([a[0],b[1],a[2]+b[2],a[3]+b[3]])
    vals=np.empty(len(ux),float)
    for a,b,su,ct in blocks: vals[a:b]=su/ct
    return ux,vals

def predict_isotonic(model,x):
    ux,vals=model
    ix=np.searchsorted(ux,np.asarray(x,float),side='right')-1
    return vals[np.clip(ix,0,len(vals)-1)]

def metrics(y,p):
    p=np.clip(np.asarray(p,float),EPS,1-EPS); y=np.asarray(y,int)
    bins=np.minimum((p*10).astype(int),9)
    ece=0.0
    for b in range(10):
        m=bins==b
        if m.any(): ece += m.mean()*abs(p[m].mean()-y[m].mean())
    return {'brier':float(np.mean((p-y)**2)),
            'nll':float(-np.mean(y*np.log(p)+(1-y)*np.log(1-p))),
            'ece_10_equal_width':float(ece)}

def main():
    raw=json.loads(SRC.read_text(encoding='utf-8'))
    train=[r for r in raw['records'] if r['split']=='eval1' and r['label'] in ('same','different')]
    test=[r for r in raw['records'] if r['split']=='eval2' and r['label'] in ('same','different')]
    xtr=np.array([r['score'] for r in train],float).reshape(-1,1)
    ytr=np.array([r['label']=='same' for r in train],int)
    xte=np.array([r['score'] for r in test],float)
    yte=np.array([r['label']=='same' for r in test],int)
    lr=fit_platt(xtr[:,0],ytr)
    iso=fit_isotonic(xtr[:,0],ytr)
    pred={
      'linear_rescale':np.clip((xte+1)/2,EPS,1-EPS),
      'platt_eval1_to_eval2':sigmoid(lr[0]*xte+lr[1]),
      'isotonic_eval1_to_eval2':predict_isotonic(iso,xte),
    }
    # Cluster bootstrap Eval2 sessions. Both enrollment conditions and all
    # labelled chunks from each selected session are retained together.
    sessions=sorted({r['session'] for r in test})
    by={s:np.array([i for i,r in enumerate(test) if r['session']==s],int) for s in sessions}
    rng=np.random.default_rng(SEED); ci={name:{k:[] for k in ('brier','nll','ece_10_equal_width')} for name in pred}
    for _ in range(REPS):
        draw=rng.choice(sessions,size=len(sessions),replace=True)
        idx=np.concatenate([by[s] for s in draw])
        for name,p in pred.items():
            m=metrics(yte[idx],p[idx])
            for k in ci[name]: ci[name][k].append(m[k])
    results=[]
    for name,p in pred.items():
        m=metrics(yte,p)
        row={'method':name,'fit_sessions':len({r['session'] for r in train}),
             'eval_sessions':len(sessions),'fit_rows':len(train),'eval_rows':len(test),
             'positive_rate_eval2':float(yte.mean()),**m}
        for k,vals in ci[name].items(): row[k+'_ci95_low']=float(np.quantile(vals,.025));row[k+'_ci95_high']=float(np.quantile(vals,.975))
        results.append(row)
    report={'analysis':'post-hoc cross-set calibration transfer diagnostic for frozen cosine scores',
      'fit_split':'Eval1','evaluation_split':'Eval2','fit_unit':'clean annotated speech chunks; same and different classes only',
      'class_definition':'same-speaker versus different-speaker clean chunk labels from the external transfer audit',
      'ambiguous_and_overlap_excluded':True,'route_or_threshold_changed':False,
      'threshold_0_30_changed':False,'calibration_methods':['linear rescaling of cosine to [0,1]','Platt logistic map fit on Eval1','isotonic map fit on Eval1'],
      'platt_parameters':{'slope':float(lr[0]),'intercept':float(lr[1])},
      'uncertainty':'20,000 Eval2 session-cluster bootstrap replicates; percentile 95% intervals',
      'seed':SEED,'results':results,'input_sha256':hashlib.sha256(SRC.read_bytes()).hexdigest(),
      'public_output_has_no_session_or_speaker_ids':True}
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'cosine_calibration_transfer.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    with (OUT/'cosine_calibration_transfer.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(results[0]));w.writeheader();w.writerows(results)
    print(json.dumps(report,indent=2))
if __name__=='__main__': main()
