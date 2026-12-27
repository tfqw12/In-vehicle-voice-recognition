"""Check far/near channel timing alignment on annotated target-only speech.

The audit uses log-RMS envelopes and reports alignment reliability. It does not
claim that a close-microphone track is a sample-exact clean source reference.
"""
from __future__ import annotations
import csv
import json
from pathlib import Path
import numpy as np
import soundfile as sf
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.target_benchmark.protocol import canonical
LOCAL=ROOT/'results/local/target_speaker_v1/stage7'
PUBLIC=ROOT/'results/public/target_speaker_v1/stage7'
RATE=16000
HOP=160  # 10 ms envelope frames
MAX_LAG=40  # +/- 400 ms


def labels(path):
    from scripts.prepare_aishell5_car import parse_textgrid
    return [x for x in parse_textgrid(Path(path).read_text(encoding='utf-8-sig')) if canonical(x.get('text',''))]


def envelope(wave):
    n=len(wave)//HOP
    x=np.asarray(wave[:n*HOP],np.float64).reshape(n,HOP)
    return np.log(np.mean(x*x,axis=1)+1e-12)


def corr(a,b):
    a=a-a.mean();b=b-b.mean()
    den=np.sqrt(np.dot(a,a)*np.dot(b,b))
    return float(np.dot(a,b)/den) if den>1e-10 else 0.0


def main():
    rows=[]
    for split in ('Eval1','Eval2'):
        inv=json.loads((PUBLIC/f'{split.lower()}_inventory.json').read_text(encoding='utf-8'))
        for ses in inv['sessions']:
            folder=LOCAL/split.lower()/'audio'/ses['session']
            if not folder.exists(): folder=LOCAL/'enrollment_challenge'/split.lower()/'audio'/ses['session']
            far_path=folder/'DX01C01.wav'
            near={p.stem:(sf.read(p,dtype='float32')[0],labels(p.with_suffix('.TextGrid'))) for p in sorted(folder.glob('DA*.wav'))}
            duration=min(sf.info(far_path).frames/RATE, min(len(w)/RATE for w,_ in near.values()))
            far=sf.read(far_path,dtype='float32')[0][:round(duration*RATE)]
            far_env=envelope(far)
            all_near=[iv for _,ivs in near.values() for iv in ivs]
            speakers=sorted({iv['speaker'] for iv in all_near})
            eligible={p['speaker'] for p in ses['speaker_registration'] if p['registration_1s_available']}
            for participant_index,sp in enumerate(speakers,1):
                if sp not in eligible: continue
                channel=next(ch for ch,(w,ivs) in near.items() if any(iv['speaker']==sp for iv in ivs))
                wave,near_labels=near[channel]
                near_env=envelope(wave[:round(duration*RATE)])
                n=min(len(far_env),len(near_env))
                target=np.zeros(n,bool); competitor=np.zeros(n,bool)
                for iv in all_near:
                    lo=max(0,int(np.floor(float(iv['start'])*RATE/HOP)))
                    hi=min(n,int(np.ceil(float(iv['end'])*RATE/HOP)))
                    if hi>lo:(target if iv['speaker']==sp else competitor)[lo:hi]=True
                solo=target & ~competitor
                start_frame=int(np.ceil(90*RATE/HOP))
                best=[]
                for lag in range(-MAX_LAG,MAX_LAG+1):
                    lo=max(start_frame,MAX_LAG,MAX_LAG-lag)
                    hi=min(n-MAX_LAG,n-MAX_LAG-lag)
                    if hi<=lo: continue
                    i=np.arange(lo,hi)
                    keep=solo[i] & solo[i+lag]
                    if keep.sum()<100: continue
                    best.append((corr(far_env[i[keep]],near_env[i[keep]+lag]),lag,int(keep.sum())))
                if not best:
                    rows.append({'split':split,'participant_index':participant_index,'eligible_solo_frames':0,'lag_ms':None,'envelope_correlation':None,'runner_up_margin':None})
                    continue
                best.sort(reverse=True)
                top=best[0]
                runner=max((v[0] for v in best[1:] if abs(v[1]-top[1])>2),default=0.0)
                rows.append({'split':split,'participant_index':participant_index,'eligible_solo_frames':top[2],
                    'lag_ms':top[1]*10,'envelope_correlation':top[0],'runner_up_margin':top[0]-runner})
    valid=[r for r in rows if r['lag_ms'] is not None]
    lags=np.array([r['lag_ms'] for r in valid],float)
    corrs=np.array([r['envelope_correlation'] for r in valid],float)
    report={'analysis':'Post-90 s target-only log-RMS envelope lag check between DX01C01 and mapped DA near-field channels.',
        'participants_with_eligible_enrollment':len(valid),'participants_without_usable_alignment_samples':len(rows)-len(valid),
        'lag_grid_ms':[-400,400,10],'summary':{'median_lag_ms':float(np.median(lags)) if len(lags) else None,
            'lag_iqr_ms':[float(np.percentile(lags,25)),float(np.percentile(lags,75))] if len(lags) else None,
            'absolute_lag_at_most_40ms_percent':float(np.mean(np.abs(lags)<=40)*100) if len(lags) else None,
            'median_peak_envelope_correlation':float(np.median(corrs)) if len(corrs) else None,
            'participants_correlation_at_least_0_5':int(np.sum(corrs>=0.5))},
        'interpretation':'Envelope timing diagnostic only. Different microphone transfer functions, crosstalk and room acoustics remain. No waveform SI-SDR or character attribution is inferred.',
        'data_hashes':{split:json.loads((PUBLIC/f'{split.lower()}_inventory.json').read_text(encoding='utf-8'))['archive_sha256'] for split in ('Eval1','Eval2')}}
    PUBLIC.mkdir(parents=True,exist_ok=True)
    (PUBLIC/'nearfield_alignment_diagnostic.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    with (PUBLIC/'nearfield_alignment_diagnostic.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(json.dumps(report,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
