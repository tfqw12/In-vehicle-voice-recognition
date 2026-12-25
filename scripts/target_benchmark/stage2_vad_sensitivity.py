"""CPU diagnostic of raw VAD gain sensitivity with frozen model parameters."""
from collections import defaultdict
import csv
import hashlib
from pathlib import Path
import time
import numpy as np
import soundfile as sf
from scripts.target_benchmark.protocol import dump_json,load_json,intersection_seconds
from scripts.target_benchmark.stage2 import ROOT,paths,activity_labels,subset
from scripts.target_benchmark.analyze import write_csv


def gain_wave(wave,mode):
    if mode=='original':return wave.copy(),1.
    if mode=='gain2':gain=2.
    elif mode=='gain4':gain=4.
    elif mode=='rms_0.03':gain=min(8.,.03/max(float(np.sqrt(np.mean(wave.astype(np.float64)**2))),1e-8))
    else:raise ValueError(mode)
    return np.clip(wave*gain,-1,1).astype(np.float32),gain


def run(config):
    import torch
    from silero_vad import load_silero_vad,get_speech_timestamps
    torch.set_num_threads(1);base,local,public=paths(config)
    examples=load_json(ROOT/base['data_dir']/'examples.json')
    model=load_silero_vad();cache={};rows=[];start=time.perf_counter()
    modes=['original','gain2','gain4','rms_0.03']
    for i,e in enumerate(examples):
        w=sf.read(ROOT/e['audio'],dtype='float32')[0];duration=len(w)/16000
        centers=np.arange(0,duration+.25,.5)
        spans=[[max(0,c-.25),min(duration,c+.25)] for c in centers if min(duration,c+.25)>max(0,c-.25)]
        target=[(z['start'],z['end']) for z in e['intervals'] if z['speaker']==e['target_speaker']]
        speech=[(z['start'],z['end']) for z in e['intervals']]
        yt,_=activity_labels(spans,target,.25);ys,_=activity_labels(spans,speech,.25)
        key=hashlib.sha256(w.tobytes()).hexdigest()
        for mode in modes:
            if (key,mode) not in cache:
                adjusted,gain=gain_wave(w,mode)
                out=get_speech_timestamps(torch.from_numpy(adjusted),model,sampling_rate=16000,
                    min_speech_duration_ms=150,min_silence_duration_ms=150,speech_pad_ms=80)
                intervals=[[z['start']/16000,z['end']/16000] for z in out]
                yp=np.asarray([intersection_seconds(intervals,a,b)>0 for a,b in spans])
                cache[(key,mode)]=(yp,gain)
            yp,gain=cache[(key,mode)]
            rows.append({'source_id':e['id'],'split':e['split'],'subset':subset(e['target_speaker']),
                'mode':mode,'kind':e['kind'],'gain':gain,'frames':len(ys),'speech_positive_frames':int(ys.sum()),
                'target_positive_frames':int(yt.sum()),'speech_tp':int((yp&(ys==1)).sum()),
                'speech_fn':int((~yp&(ys==1)).sum()),'speech_fp':int((yp&(ys==0)).sum()),
                'speech_tn':int((~yp&(ys==0)).sum()),'target_missed_frames':int((~yp&(yt==1)).sum())})
        if i%80==0:print('VAD gain diagnostic',i+1,'/',len(examples),'elapsed',round(time.perf_counter()-start,1),flush=True)
    write_csv(public/'vad_gain_per_task.csv',rows)
    grouped=defaultdict(list)
    for r in rows:
        for p in set((r['split'],r['subset'])):grouped[(p,r['mode'])].append(r)
    summary=[]
    for (part,mode),v in sorted(grouped.items()):
        counts={k:sum(r[k] for r in v) for k in ('frames','speech_positive_frames','target_positive_frames','speech_tp','speech_fn','speech_fp','speech_tn','target_missed_frames')}
        tp,fp,fn=counts['speech_tp'],counts['speech_fp'],counts['speech_fn']
        summary.append({'partition':part,'mode':mode,**counts,'speech_f1':2*tp/max(2*tp+fp+fn,1),
            'target_miss_rate':counts['target_missed_frames']/max(counts['target_positive_frames'],1),
            'nonspeech_false_positive_rate':fp/max(fp+counts['speech_tn'],1)})
    selected=max([r for r in summary if r['partition']=='development'],key=lambda r:(r['speech_f1'],-modes.index(r['mode'])))['mode']
    write_csv(public/'vad_gain_summary.csv',summary)
    dump_json(public/'vad_gain_protocol.json',{'selection':'All development union-speech F1. Diagnostic only, excluded from frozen Stage-2 routing.',
        'selected_mode':selected,'unique_waveform_variant_calls':len(cache),'wall_seconds':time.perf_counter()-start,
        'occupancy':'Speech and target labels require 25% frame occupancy. VAD gate is active on any predicted overlap, matching frontend intersection behavior.',
        'scope':'Post-hoc failure mechanism study. The reported routing experiment remains frozen.',
        'caution':'Nonspeech frames may include unannotated vocalization and noise.'})
    print('VAD DIAGNOSTIC COMPLETE',selected,flush=True)

if __name__=='__main__':run(load_json(ROOT/'configs/target_speaker_stage2.json'))
