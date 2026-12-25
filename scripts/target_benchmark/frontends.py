"""Frozen ECAPA cosine gates, sliding target activity and WeSep verification."""
from __future__ import annotations
import argparse
import gc
import hashlib
from pathlib import Path
import sys
import time
import numpy as np
import soundfile as sf

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.target_benchmark.protocol import (canonical,choose_threshold,dump_json,file_hash,fingerprint,
    intersection_seconds,load_json,mask_audio,merge_intervals,relative)


class LocalFrontends:
    def __init__(self, config, device="cuda"):
        import torch
        for source in (
            ROOT/"upstream/wespeaker-58071902625ae6b072befda2932a38e9b38d5f26",
            ROOT/"upstream/wesep-wesep_2024",
        ):
            if source.is_dir():
                sys.path.insert(0,str(source))
        from wesep.cli.extractor import load_model_local
        self.torch=torch
        torch.set_num_threads(4)
        self.config=config
        self.device=device
        self.extractor=load_model_local(str(ROOT/config["wesep_model"]))
        self.extractor.set_device(device)
        self.extractor.set_vad(False)
        self.extractor.set_output_norm(False)
        self.speaker=self.extractor.model.spk_model
        self.speaker.eval()
        self.cache=ROOT/config["results_dir"]/'feature_cache'
        self.cache.mkdir(parents=True,exist_ok=True)
        self.model_hash=file_hash(ROOT/config["wesep_model"]/'avg_model.pt')
        self.enrollment_cache={}
        self.rate=config["sample_rate"]

    def sync(self):
        if str(self.device).startswith('cuda'):
            self.torch.cuda.synchronize()

    def embedding(self,wave):
        torch=self.torch
        if len(wave)<round(.4*self.rate) or np.max(np.abs(wave),initial=0)<1e-7:
            return np.zeros(192,np.float32)
        tensor=torch.from_numpy(np.ascontiguousarray(wave)).float().unsqueeze(0)
        feat=self.extractor.compute_fbank(tensor,sample_rate=self.rate,cmn=True).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            value=self.speaker(feat)
            if isinstance(value,tuple):value=value[-1]
        result=value.detach().float().cpu().numpy().reshape(-1)
        return result/max(np.linalg.norm(result),1e-12)

    def enrollment(self,path):
        key=str(path)
        if key not in self.enrollment_cache:
            self.enrollment_cache[key]=self.embedding(sf.read(path,dtype='float32')[0])
        return self.enrollment_cache[key]

    def features(self,wave,use_cache=True,representation="all"):
        from silero_vad import get_speech_timestamps
        torch=self.torch
        key=fingerprint({"wave":hashlib.sha256(wave.tobytes()).hexdigest(),"model":self.model_hash,
                         "window":self.config['embedding_window_seconds'],"hop":self.config['embedding_hop_seconds'],
                         "segment":self.config['segment_max_seconds'],"feature_version":1})
        if representation!="all":
            key=fingerprint({"all_features_key":key,"representation":representation})
        path=self.cache/f'{key}.npz'
        if use_cache and path.exists():
            with np.load(path) as stored:
                return {k:stored[k] for k in stored.files},True
        self.sync();start=time.perf_counter()
        vad=get_speech_timestamps(torch.from_numpy(wave.copy()),self.extractor.vad,sampling_rate=self.rate,
                                  min_speech_duration_ms=150,min_silence_duration_ms=150,speech_pad_ms=80)
        vad_intervals=[[x['start']/self.rate,x['end']/self.rate] for x in vad]
        duration=len(wave)/self.rate
        segment=[]
        for a,b in vad_intervals:
            count=max(1,int(np.ceil((b-a)/self.config['segment_max_seconds'])))
            edges=np.linspace(a,b,count+1)
            segment.extend(zip(edges[:-1],edges[1:]))
        frame=[];hop=self.config['embedding_hop_seconds'];half=self.config['embedding_window_seconds']/2
        centers=np.arange(0,duration+hop/2,hop)
        for center in centers:
            a,b=max(0,center-half),min(duration,center+half)
            if b<=a:continue
            gate_a,gate_b=max(0,center-hop/2),min(duration,center+hop/2)
            frame.append((a,b,gate_a,gate_b))
        def encode(spans):
            return np.asarray([self.embedding(wave[round(a*self.rate):round(b*self.rate)])
                               if intersection_seconds(vad_intervals,a,b)>.05 else np.zeros(192,np.float32)
                               for a,b in spans],dtype=np.float32).reshape(-1,192)
        segment_emb=encode(segment) if representation in ("all","segment") else np.zeros((len(segment),192),np.float32)
        frame_emb=encode([(a,b) for a,b,_,_ in frame]) if representation in ("all","frame") else np.zeros((len(frame),192),np.float32)
        self.sync();elapsed=time.perf_counter()-start
        result={'vad':np.asarray(vad_intervals,dtype=np.float64).reshape(-1,2),
                'segment_spans':np.asarray(segment,dtype=np.float64).reshape(-1,2),'segment_emb':segment_emb,
                'frame_spans':np.asarray(frame,dtype=np.float64).reshape(-1,4),'frame_emb':frame_emb,
                'seconds':np.asarray(elapsed)}
        if use_cache:
            np.savez_compressed(path,**result)
        return result,False

    def extract(self,wave,enrollment):
        torch=self.torch
        registered=sf.read(enrollment,dtype='float32')[0]
        self.sync();start=time.perf_counter()
        speech=self.extractor.extract_speech_from_pcm(torch.from_numpy(wave.copy()).unsqueeze(0),self.rate,
                   torch.from_numpy(registered.copy()).unsqueeze(0),self.rate)
        self.sync();elapsed=time.perf_counter()-start
        result=speech.detach().float().cpu().numpy().reshape(-1)
        if not np.isfinite(result).all():
            raise ValueError('Nonfinite extractor output')
        peak=float(np.max(np.abs(result),initial=0.))
        if peak>1e-12:
            result=result/peak*.9
        else:
            result=np.zeros_like(result)
        if len(result)!=len(wave):
            raise ValueError('Extraction changed audio duration')
        return result,elapsed


def score_features(features,embedding,mode):
    field='segment' if mode=='segment' else 'frame'
    return features[field+'_emb']@embedding


def gate_intervals(features,scores,threshold,mode):
    if mode=='segment':
        return [[float(a),float(b)] for (a,b),score in zip(features['segment_spans'],scores) if score>=threshold]
    active=[]
    for (_,_,a,b),score in zip(features['frame_spans'],scores):
        if score>=threshold:
            active.extend([max(a,v0),min(b,v1)] for v0,v1 in features['vad'] if min(b,v1)>max(a,v0))
    return merge_intervals(active)


def registration_variants(row,data,seed):
    rate=16000
    base=ROOT/row['enrollment']['audio']
    wave=sf.read(base,dtype='float32')[0]
    output=data/'registration_variants';output.mkdir(exist_ok=True)
    short=output/f"{row['session']}_{row['target_speaker']}_short.wav"
    noisy=output/f"{row['session']}_{row['target_speaker']}_noisy.wav"
    if not short.exists():sf.write(short,wave[:rate],rate,subtype='FLOAT')
    if not noisy.exists():
        rng=np.random.default_rng(seed+int(row['session'])+sum(map(ord,row['target_speaker'])))
        noise=rng.standard_normal(len(wave)).astype(np.float32)
        noise*=np.sqrt(np.mean(wave**2)/max(np.mean(noise**2),1e-12))
        sf.write(noisy,wave+noise,rate,subtype='FLOAT')
    return {'same_session':base,'short_1s':short,'cross_session':ROOT/row['cross_session_enrollment']['audio'],
            'noisy_0db':noisy,'wrong_speaker':ROOT/row['wrong_enrollment']['audio']}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=ROOT/'configs/target_speaker_v1.json')
    parser.add_argument('--device',default='cuda')
    args=parser.parse_args()
    config=load_json(args.config);data=ROOT/config['data_dir'];output=ROOT/config['results_dir']
    output.mkdir(parents=True,exist_ok=True)
    protocol=load_json(data/'protocol.json')
    if protocol['config_sha256']!=fingerprint(config):raise ValueError('Config differs from frozen protocol')
    examples=load_json(data/'examples.json')
    frontend=LocalFrontends(config,args.device)
    calibration_path=output/'thresholds.json'
    # Only development recordings and labels participate in threshold selection.
    if not calibration_path.exists():
        records={'speaker_gate':[],'target_vad':[],'wesep_verify':[]}
        for i,row in enumerate(x for x in examples if x['split']=='development' and x['kind']!='synthetic_silence'):
            wave=sf.read(ROOT/row['audio'],dtype='float32')[0]
            embedding=frontend.enrollment(ROOT/row['enrollment']['audio'])
            features,_=frontend.features(wave)
            extraction_path=output/'extracted'/f"{row['id']}_same_session.wav";extraction_path.parent.mkdir(exist_ok=True)
            if extraction_path.exists():extracted=sf.read(extraction_path,dtype='float32')[0]
            else:
                extracted,elapsed=frontend.extract(wave,ROOT/row['enrollment']['audio'])
                sf.write(extraction_path,extracted,16000,subtype='FLOAT')
                dump_json(extraction_path.with_suffix('.timing.json'),{'seconds':elapsed})
            extracted_features,_=frontend.features(extracted)
            target=[(x['start'],x['end']) for x in row['intervals'] if x['speaker']==row['target_speaker']]
            for method,feat,mode in [('speaker_gate',features,'segment'),('target_vad',features,'frame'),('wesep_verify',extracted_features,'frame')]:
                scores=score_features(feat,embedding,mode)
                spans=feat['segment_spans'] if mode=='segment' else feat['frame_spans'][:,:2]
                for (a,b),score in zip(spans,scores):
                    if intersection_seconds(feat['vad'],a,b)<=.05:continue
                    label=intersection_seconds(target,a,b)/max(b-a,1e-8)>=config['target_occupancy_threshold']
                    records[method].append({'split':'development','score':float(score),'label':bool(label)})
            if i%10==0:print('Calibration feature item',i,row['id'],flush=True)
        thresholds={method:choose_threshold(rows,config['threshold_grid']) for method,rows in records.items()}
        calibration={'config_sha256':fingerprint(config),'protocol_sha256':file_hash(data/'protocol.json'),
                     'model_sha256':frontend.model_hash,'methods':thresholds,'fit_split':'development',
                     'interpretation':'Simple cosine threshold selection. No probability calibration or model training.'}
        dump_json(calibration_path,calibration)
        dump_json(ROOT/config['public_dir']/'thresholds.json',calibration)
    calibration=load_json(calibration_path)
    if calibration['config_sha256']!=fingerprint(config) or calibration['model_sha256']!=frontend.model_hash:
        raise ValueError('Cached thresholds differ from model or configuration')
    derived=output/'derived';derived.mkdir(exist_ok=True)
    tasks=[]
    for index,row in enumerate(examples):
        conditions=['same_session']
        if row['kind']=='conversation' and row['index']<config['registration_windows_per_session']:
            conditions+=config['registration_conditions']
        variants=registration_variants(row,data,config['seed'])
        wave=sf.read(ROOT/row['audio'],dtype='float32')[0]
        features,_=frontend.features(wave)
        for condition in conditions:
            enroll=variants[condition]
            embedding=frontend.enrollment(enroll)
            meta_path=derived/f"{row['id']}_{condition}.json"
            if meta_path.exists():
                stored=load_json(meta_path)
                if stored['config_sha256']!=fingerprint(config):raise ValueError('Derived config mismatch')
                tasks.extend(stored['tasks']);continue
            # Extra registration conditions exercise only enrollment-dependent methods.
            methods=config['methods'] if condition=='same_session' else ['speaker_gate','target_vad','wesep','wesep_verify']
            needs_extract='wesep' in methods
            extracted=wave
            extraction_seconds=0.
            ef=features
            if needs_extract:
                extraction_path=output/'extracted'/f"{row['id']}_{condition}.wav";extraction_path.parent.mkdir(exist_ok=True)
                if extraction_path.exists():
                    extracted=sf.read(extraction_path,dtype='float32')[0]
                    extraction_seconds=load_json(extraction_path.with_suffix('.timing.json'))['seconds']
                else:
                    extracted,extraction_seconds=frontend.extract(wave,enroll)
                    sf.write(extraction_path,extracted,16000,subtype='FLOAT')
                    dump_json(extraction_path.with_suffix('.timing.json'),{'seconds':extraction_seconds})
                ef,_=frontend.features(extracted)
            local=[]
            for method in methods:
                begin=time.perf_counter()
                if method=='raw':audio=ROOT/row['audio'];intervals=[[0,row['duration']]]
                elif method=='nearfield':audio=ROOT/row['nearfield'];intervals=[[0,row['duration']]]
                elif method=='wesep':audio=extraction_path;intervals=[[0,row['duration']]]
                else:
                    audio=derived/f"{row['id']}_{condition}_{method}.wav"
                    if method=='vad':intervals=features['vad'].tolist();source=wave
                    elif method=='oracle_activity':
                        intervals=[[max(0,x['start']-.05),min(row['duration'],x['end']+.05)] for x in row['intervals'] if x['speaker']==row['target_speaker']];source=wave
                    else:
                        mode='segment' if method=='speaker_gate' else 'frame'
                        feat=ef if method=='wesep_verify' else features
                        scores=score_features(feat,embedding,mode)
                        intervals=gate_intervals(feat,scores,calibration['methods'][method]['selected'],mode)
                        source=extracted if method=='wesep_verify' else wave
                    sf.write(audio,mask_audio(source,intervals),16000,subtype='FLOAT')
                task={'id':f"{row['id']}__{condition}__{method}",'source_id':row['id'],'method':method,
                      'registration':condition,'audio':relative(audio),'reference':row['reference'],
                      'split':row['split'],'session':row['session'],'speaker':row['target_speaker'],
                      'kind':row['kind'],'duration':row['duration'],'retained_intervals':merge_intervals(intervals),
                      'mask_write_seconds':time.perf_counter()-begin,
                      'cached_raw_feature_seconds':float(features['seconds']) if method in ('vad','speaker_gate','target_vad') else 0.,
                      'cached_extraction_seconds':extraction_seconds if method in ('wesep','wesep_verify') else 0.,
                      'cached_extracted_feature_seconds':float(ef['seconds']) if method=='wesep_verify' else 0.,
                      'registration_audio':relative(enroll)}
                local.append(task)
            dump_json(meta_path,{'config_sha256':fingerprint(config),'tasks':local})
            tasks.extend(local)
        if index%10==0:print('Frontend item',index+1,'/',len(examples),'tasks',len(tasks),row['id'],flush=True)
    dump_json(output/'tasks.json',tasks)
    dump_json(output/'frontend_environment.json',{'torch':frontend.torch.__version__,'device':args.device,
              'gpu':frontend.torch.cuda.get_device_name(0) if frontend.torch.cuda.is_available() else None,
              'peak_allocated_bytes':frontend.torch.cuda.max_memory_allocated() if frontend.torch.cuda.is_available() else None,
              'config_sha256':fingerprint(config),'weights_sha256':frontend.model_hash,'tasks':len(tasks)})
    print('FRONTENDS COMPLETE',len(tasks),flush=True)


if __name__=='__main__':main()
