"""Development-screened soft attenuation after the hard-gating failure analysis."""
from __future__ import annotations
import argparse
import hashlib
import shutil
import numpy as np
import soundfile as sf
from scripts.target_benchmark.protocol import load_json,dump_json,mask_audio,merge_intervals,file_hash
from scripts.target_benchmark.stage2 import ROOT,paths,infer
from scripts.target_benchmark.stage4 import inputs,provenance,select

CONFIG='configs/target_speaker_stage4_soft.json'


def soft_wave(parent,hard,spans,x,v,c):
    """Attenuate selected hard-rejected samples without normalization or amplification."""
    if parent.shape!=hard.shape:raise ValueError('Mismatched waveform shape')
    gain=v['gain']
    if not 0<=gain<=1:raise ValueError('Invalid gain')
    if v['mode']=='hard':return hard.copy()
    eligible=(hard==0)&(parent!=0)
    if v['mode']=='uncertain':
        active=(np.maximum(x[:,0],x[:,1])>=c['uncertain_lower_cosine'])&(x[:,10]>.5)
        intervals=[s for s,on in zip(spans,active) if on]
        eligible&=mask_audio(np.ones_like(parent),intervals)>.5
    elif v['mode']=='short':
        islands=merge_intervals([s for s,on in zip(spans,x[:,4]>=c['active_fraction']) if on])
        eligible&=mask_audio(np.ones_like(parent),[(a,b) for a,b in islands if b-a<=c['maximum_island_seconds']])>.5
    elif v['mode']!='uniform':raise ValueError(v['mode'])
    out=hard.copy();out[eligible]=parent[eligible]*gain
    return out


def run(c,phase):
    base,local,public,d,x=inputs(c);hardc=load_json(ROOT/c['hard_config']);_,hl,hp=paths(hardc)
    own={'soft_source_sha256':file_hash(__file__),'hard_config_sha256':file_hash(ROOT/c['hard_config'])}
    if (local/'frozen_soft.json').exists() and load_json(local/'frozen_soft.json')!=own:raise ValueError('Soft protocol changed')
    dump_json(local/'frozen_soft.json',own)
    pv=provenance(c,d)
    if phase=='development':
        dump_json(local/'frozen_protocol.json',pv)
        dump_json(public/'protocol.json',dict(pv,**own,config=c,
            history='Follow-up proposed after Stage-4 hard-gate evaluation. Selection uses development calibration ASR only.',
            normalization='No normalization after gain. Parent-zero samples remain zero. Existing hard-kept samples are identical.'))
        variants=c['variants']
    else:
        selected=load_json(local/'selected.json')
        if selected['provenance']!=pv:raise ValueError('Selection provenance changed')
        variants=[v for v in c['variants'] if v['name'] in selected['evaluate_variants']]
    prior=load_json(hl/('predictions_'+phase+'.json'))
    controls={(p['source_id'],p['registration'],p['method']):p for p in prior}
    parents={(p['source_id'],p['registration']):p for p in load_json(ROOT/base['results_dir']/'tasks.json') if p['method']=='wesep_verify'}
    audio=local/'audio';audio.mkdir(exist_ok=True);tasks=[]
    for r in d['rows']:
        if phase=='development' and (r['partition']!='calibration' or r['registration']!='same_session'):continue
        if phase=='evaluation' and r['partition']!='evaluation':continue
        key=r['source_id'],r['registration'];parent,rate=sf.read(ROOT/parents[key]['audio'],dtype='float32')
        hard=controls[*key,'cosine_025'];hardwave=sf.read(ROOT/hard['audio'],dtype='float32')[0]
        for v in variants:
            control=controls[*key,'cosine_original'] if v['mode']=='original' else hard
            out=sf.read(ROOT/control['audio'],dtype='float32')[0] if v['mode']=='original' else soft_wave(parent,hardwave,r['spans'],x[r['start']:r['end']],v,c)
            zero=not bool(np.any(out));path=audio/(hashlib.sha256(out.astype('<f4').tobytes()).hexdigest()+'.wav')
            if not path.exists():sf.write(path,out,rate,subtype='FLOAT')
            t={k:r[k] for k in ('source_id','session','speaker','split','kind','registration','duration','subset')}
            t.update(id=r['source_id']+'__'+r['registration']+'__'+v['name'],method=v['name'],
                audio=path.relative_to(ROOT).as_posix(),zero_guard=zero,gain=v['gain'],mode=v['mode'])
            tasks.append(t)
    dump_json(local/('tasks_'+phase+'.json'),tasks);dump_json(local/'tasks.json',[t for t in tasks if not t['zero_guard']])
    cache=local/'asr_cache';cache.mkdir(exist_ok=True)
    for p in sorted((hl/'asr_cache').glob('*.json')):
        if not (cache/p.name).exists():shutil.copy2(p,cache/p.name)
    infer(c)
    found={p['id']:p for p in load_json(local/'predictions.json')}
    results=[dict(t,prediction='',token_cap_hit=False) if t['zero_guard'] else found[t['id']] for t in tasks]
    dump_json(local/('predictions_'+phase+'.json'),results)
    if phase=='development':select(c)
    print('SOFT',phase,'COMPLETE',len(results),flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['development','evaluation']);args=parser.parse_args()
    run(load_json(ROOT/CONFIG),args.phase)

if __name__=='__main__':main()
