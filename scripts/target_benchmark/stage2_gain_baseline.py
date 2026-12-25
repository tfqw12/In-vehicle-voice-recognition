"""Development-selected raw VAD gain baseline with original waveform and ECAPA."""
import argparse
from pathlib import Path
import hashlib
import numpy as np
import soundfile as sf
from scripts.target_benchmark.protocol import (dump_json,load_json,mask_audio,fingerprint,
    file_hash,intersection_seconds)
from scripts.target_benchmark.stage2 import ROOT,paths,infer,subset
from scripts.target_benchmark.frontends import LocalFrontends,gate_intervals,score_features
from scripts.target_benchmark.stage2_vad_sensitivity import gain_wave


def prepare(config,device='cpu'):
    import torch
    from silero_vad import get_speech_timestamps
    base,local,public=paths(config)
    protocol=load_json(public/'vad_gain_protocol.json');mode=protocol['selected_mode']
    frontend=LocalFrontends(base,device=device)
    examples=load_json(ROOT/base['data_dir']/'examples.json');tasks=[];features={}
    output=local/'gain_baseline';audio=output/'audio';audio.mkdir(parents=True,exist_ok=True)
    threshold=load_json(ROOT/base['results_dir']/'thresholds.json')['methods']['target_vad']['selected']
    new_embeddings=0
    for i,e in enumerate(examples):
        wave=sf.read(ROOT/e['audio'],dtype='float32')[0];key=hashlib.sha256(wave.tobytes()).hexdigest()
        if key not in features:
            raw,_=frontend.features(wave)
            raw={k:np.copy(v) for k,v in raw.items()}
            adjusted,_=gain_wave(wave,mode)
            vad=get_speech_timestamps(torch.from_numpy(adjusted),frontend.extractor.vad,sampling_rate=16000,
                min_speech_duration_ms=150,min_silence_duration_ms=150,speech_pad_ms=80)
            raw['vad']=np.asarray([[v['start']/16000,v['end']/16000] for v in vad]).reshape(-1,2)
            for j,(a,b,c,d) in enumerate(raw['frame_spans']):
                # Reuse frozen embeddings whenever the original VAD already permitted encoding.
                if np.linalg.norm(raw['frame_emb'][j])<.1 and intersection_seconds(raw['vad'],a,b)>.05:
                    raw['frame_emb'][j]=frontend.embedding(wave[round(a*16000):round(b*16000)])
                    new_embeddings+=1
            features[key]=raw
        raw=features[key];embedding=frontend.enrollment(ROOT/e['enrollment']['audio'])
        spans=gate_intervals(raw,score_features(raw,embedding,'frame'),threshold,'frame')
        path=audio/f"{e['id']}.wav";sf.write(path,mask_audio(wave,spans),16000,subtype='FLOAT')
        tasks.append({'id':e['id']+'__same_session__gain_target_vad','source_id':e['id'],
            'session':e['session'],'speaker':e['target_speaker'],'split':e['split'],'kind':e['kind'],
            'registration':'same_session','duration':e['duration'],'method':'gain_target_vad','subset':subset(e['target_speaker']),
            'audio':path.relative_to(ROOT).as_posix(),'retained_intervals':spans})
        if i%60==0:print('GAIN BASELINE',i+1,'/',len(examples),'new frame embeddings',new_embeddings,flush=True)
    dump_json(output/'tasks.json',tasks)
    dump_json(public/'gain_baseline_protocol.json',{'selected_gain_mode':mode,'cosine_threshold':threshold,
        'selection':'Union-speech development F1 from independent diagnostic. No evaluation threshold retuning.',
        'audio_policy':'Gain affects VAD input only. ECAPA features and ASR use original farfield amplitude.',
        'scope':'Post-hoc simple-baseline follow-up. Existing neural models and evaluation routes remain frozen.',
        'new_frame_embeddings':new_embeddings,'unique_waveforms':len(features),'source_sha256':file_hash(Path(__file__))})


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('step',choices=['prepare','infer','all'])
    ap.add_argument('--device',default='cpu');args=ap.parse_args()
    config=load_json(ROOT/'configs/target_speaker_stage2.json')
    if args.step in ('prepare','all'):prepare(config,args.device)
    if args.step in ('infer','all'):
        config={**config,'local_dir':config['local_dir']+'/gain_baseline','public_dir':config['public_dir']+'/gain_baseline'}
        infer(config)
if __name__=='__main__':main()
