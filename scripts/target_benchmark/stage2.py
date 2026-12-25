"""Frozen-speaker activity models, calibration and annotation-free local routing."""
from __future__ import annotations
import argparse
from collections import defaultdict
import importlib.metadata
from pathlib import Path
import platform
import sys
import time
import numpy as np
import soundfile as sf
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.evaluate import edit_counts
from scripts.target_benchmark.protocol import (canonical, dump_json, file_hash,
    fingerprint, intersection_seconds, load_json, merge_intervals)
from scripts.target_benchmark.analyze import (attribute_sd, metrics,
    paired_bootstrap, utterance_features, write_csv)
FEATURES = ['raw_cosine','extracted_cosine','raw_extracted_cosine',
    'raw_vad_fraction','extracted_vad_fraction','raw_dbfs','extracted_dbfs',
    'raw_cosine_context_mean','extracted_cosine_context_mean',
    'raw_embedding_available','extracted_embedding_available','enrollment_seconds']
SPEAKER_FEATURES = [0,1,7,8]


def paths(config):
    base=load_json(ROOT/config['base_config'])
    local,public=ROOT/config['local_dir'],ROOT/config['public_dir']
    local.mkdir(parents=True,exist_ok=True)
    public.mkdir(parents=True,exist_ok=True)
    return base,local,public


def validate_split(config,examples):
    fit,cal=set(config['fit_sessions']),set(config['calibration_sessions'])
    dev={e['session'] for e in examples if e['split']=='development'}
    ev={e['session'] for e in examples if e['split']=='evaluation'}
    if fit&cal or (fit|cal)!=dev or (fit|cal)&ev:
        raise ValueError('Invalid fitting/calibration partition')
    ds={e['target_speaker'] for e in examples if e['session'] in fit|cal}
    es={e['target_speaker'] for e in examples if e['session'] in ev}
    if ds&es:raise ValueError('Evaluation speakers overlap development')


def partition(session,config):
    if session in config['fit_sessions']:return 'fit'
    if session in config['calibration_sessions']:return 'calibration'
    return 'evaluation'


def subset(speaker):
    return ('internal_eval1' if speaker in ('P0181','P0182') else
        'internal_eval2' if speaker in ('P0111','P0112') else 'development')


def activity_labels(spans,intervals,threshold):
    occupancy=np.asarray([intersection_seconds(intervals,a,b)/max(b-a,1e-9) for a,b in spans])
    return (occupancy>=threshold).astype(np.int64),occupancy


def frame_features(raw,extracted,enrollment,wave,extracted_wave,enrollment_seconds,rate=16000):
    """Observable inference inputs only. Annotation fields have no role here."""
    spans=np.asarray(raw['frame_spans'])[:,2:4]
    if not np.allclose(raw['frame_spans'],extracted['frame_spans']):
        raise ValueError('Feature frame grids differ')
    r,e=raw['frame_emb']@enrollment,extracted['frame_emb']@enrollment
    def smoothing(v):
        return np.asarray([v[max(0,i-1):min(len(v),i+2)].mean() for i in range(len(v))])
    def energies(w):
        cum=np.r_[0.,np.cumsum(np.asarray(w,np.float64)**2)]
        out=[]
        for a,b in spans:
            lo,hi=max(0,round(a*rate)),min(len(w),round(b*rate))
            out.append(10*np.log10(max((cum[hi]-cum[lo])/max(hi-lo,1),1e-12)))
        return out
    x=np.column_stack([r,e,np.sum(raw['frame_emb']*extracted['frame_emb'],axis=1),
        [intersection_seconds(raw['vad'],a,b)/max(b-a,1e-9) for a,b in spans],
        [intersection_seconds(extracted['vad'],a,b)/max(b-a,1e-9) for a,b in spans],
        energies(wave),energies(extracted_wave),smoothing(r),smoothing(e),
        np.linalg.norm(raw['frame_emb'],axis=1)>.1,
        np.linalg.norm(extracted['frame_emb'],axis=1)>.1,np.full(len(spans),enrollment_seconds)])
    return x.astype(np.float32),spans


def prepare(config):
    from scripts.target_benchmark.frontends import LocalFrontends
    base,local,public=paths(config)
    examples=load_json(ROOT/base['data_dir']/'examples.json');validate_split(config,examples)
    ex={e['id']:e for e in examples}
    tasks=[t for t in load_json(ROOT/base['results_dir']/'tasks.json') if t['method']=='wesep_verify']
    signature=fingerprint({'config':config,'base':base,
        'examples':file_hash(ROOT/base['data_dir']/'examples.json'),
        'tasks':file_hash(ROOT/base['results_dir']/'tasks.json'),
        'source':file_hash(Path(__file__)),
        'speaker_checkpoint':file_hash(ROOT/base['wesep_model']/'avg_model.pt')})
    if (local/'dataset.json').exists() and load_json(local/'dataset.json')['signature']==signature:
        print('Feature dataset already current',flush=True);return
    frontend=LocalFrontends(base)
    xs,ys,occupancies,rows=[],[],[],[]
    offset=0;cache_hits=0;started=time.perf_counter()
    for i,t in enumerate(tasks):
        e=ex[t['source_id']];w=sf.read(ROOT/e['audio'],dtype='float32')[0]
        ep=ROOT/base['results_dir']/'extracted'/f"{e['id']}_{t['registration']}.wav"
        ew=sf.read(ep,dtype='float32')[0]
        r,hit=frontend.features(w);cache_hits+=int(hit)
        ef,hit=frontend.features(ew);cache_hits+=int(hit)
        emb=frontend.enrollment(ROOT/t['registration_audio'])
        x,spans=frame_features(r,ef,emb,w,ew,sf.info(ROOT/t['registration_audio']).duration)
        identity=e['wrong_enrollment']['speaker'] if t['registration']=='wrong_speaker' else e['target_speaker']
        target=[(z['start'],z['end']) for z in e['intervals'] if z['speaker']==identity]
        y,occ=activity_labels(spans,target,config['frame_positive_occupancy'])
        n=len(x);xs.append(x);ys.append(y);occupancies.append(occ)
        rows.append({k:t[k] for k in ('source_id','session','speaker','split','kind','registration','duration')})
        rows[-1].update(start=offset,end=offset+n,spans=spans.tolist(),registered_speaker=identity,
            window_label=bool(sum(b-a for a,b in target)>.1),partition=partition(t['session'],config),subset=subset(t['speaker']))
        offset+=n
        if i%40==0:print('Features',i+1,'/',len(tasks),'cache hits',cache_hits,'elapsed',round(time.perf_counter()-started,1),flush=True)
    np.savez_compressed(local/'frames.npz',x=np.vstack(xs),y=np.concatenate(ys),occupancy=np.concatenate(occupancies))
    dump_json(local/'dataset.json',{'signature':signature,'features':FEATURES,'rows':rows,'cache_hits':cache_hits,'wall_seconds':time.perf_counter()-started})
    dump_json(public/'data_protocol.json',{'version':config['version'],'config_sha256':fingerprint(config),
        'feature_dataset_signature':signature,'fit_sessions':config['fit_sessions'],
        'calibration_sessions':config['calibration_sessions'],'window_tasks':len(rows),'frames':offset,
        'fit_registrations':['same_session'],
        'label_policy':'Central gate occupancy >= 0.25 for actual registered identity. Window presence > 0.1 seconds activity.',
        'selection':'Session-disjoint development fit/calibration. Evaluation speakers are disjoint. Calibration sessions also select thresholds.',
        'scope':config['scope'],'features':FEATURES,
        'gain_policy':'Extracted dBFS is a normalized model feature. Physical suppression claims require gain correction.',
        'reused_feature_calls':cache_hits})


def read_dataset(local):
    d=load_json(local/'dataset.json')
    with np.load(local/'frames.npz') as f:return d,f['x'],f['y'],f['occupancy']


def decision(model,x):
    p=np.clip(model.predict_proba(x)[:,1],1e-6,1-1e-6)
    return np.log(p/(1-p))


def probabilities(model,calibrator,x):
    score=decision(model,x)
    return calibrator.predict_proba(score.reshape(-1,1))[:,1] if calibrator is not None else 1/(1+np.exp(-score))


def probability_metrics(y,p):
    from sklearn.metrics import average_precision_score,brier_score_loss,log_loss,roc_auc_score
    y=np.asarray(y);p=np.clip(np.asarray(p),1e-8,1-1e-8);ece=0.
    for lo,hi in zip(np.linspace(0,1,11)[:-1],np.linspace(0,1,11)[1:]):
        m=(p>=lo)&((p<hi) if hi<1 else (p<=hi))
        if m.any():ece+=m.mean()*abs(y[m].mean()-p[m].mean())
    return {'n':len(y),'positive_rate':float(y.mean()),'brier':float(brier_score_loss(y,p)),
        'nll':float(log_loss(y,p,labels=[0,1])),'ece_10_equal_width':float(ece),
        'auroc':float(roc_auc_score(y,p)) if len(set(y))>1 else None,
        'average_precision':float(average_precision_score(y,p)) if y.sum() else None}


def choose_cut(y,p,grid,min_recall):
    trials=[]
    for t in grid:
        yp=np.asarray(p)>=t;y=np.asarray(y).astype(bool)
        tp=int((yp&y).sum());fn=int((~yp&y).sum());fp=int((yp&~y).sum());tn=int((~yp&~y).sum())
        trials.append({'threshold':t,'recall':tp/max(tp+fn,1),'specificity':tn/max(tn+fp,1),
            'f2':5*tp/max(5*tp+4*fn+fp,1)})
    feasible=[r for r in trials if r['recall']>=min_recall]
    selected=max(feasible,key=lambda r:(r['specificity'],r['f2'],-r['threshold'])) if feasible else max(trials,key=lambda r:(r['recall'],r['specificity']))
    return selected['threshold'],trials


def aggregate_features(x,p,spans):
    lengths=np.diff(np.asarray(spans),axis=1).ravel()
    return np.asarray([np.average(p,weights=lengths),np.max(p),np.percentile(p,90),np.sum(lengths*(p>=.5)),
        np.mean(x[:,3]),np.mean(x[:,4]),np.max(x[:,0]),np.max(x[:,1]),np.mean(x[:,5]),np.mean(x[:,6])],np.float32)


def train(config):
    import joblib
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    base,local,public=paths(config);d,x,y,occ=read_dataset(local);rows=d['rows']
    previous=None
    if (local/'probabilities.npz').exists():
        with np.load(local/'probabilities.npz') as stored:
            previous={k:stored[k].copy() for k in stored.files}
    fit=np.zeros(len(y),bool);cal=fit.copy()
    for r in rows:
        if r['registration']=='same_session' and r['partition'] in ('fit','calibration'):
            (fit if r['partition']=='fit' else cal)[r['start']:r['end']]=True
    result_rows=[];models={};frozen={};timing=[];primary_prob=None
    specs=[('cosine_logistic',42),('no_speaker_mlp',42)]+[('conditioned_mlp',s) for s in config['training_seeds']]
    for name,seed in specs:
        xx=x.copy()
        if name=='no_speaker_mlp':xx[:,SPEAKER_FEATURES]=0
        learner=(LogisticRegression(C=1.,max_iter=1000,random_state=seed) if name=='cosine_logistic'
            else MLPClassifier(hidden_layer_sizes=(config['hidden_units'],),alpha=.01,max_iter=config['max_iter'],
                random_state=seed,early_stopping=False,tol=1e-5))
        cols=[0] if name=='cosine_logistic' else list(range(x.shape[1]))
        xx=xx[:,cols];model=make_pipeline(StandardScaler(),learner)
        start=time.perf_counter();model.fit(xx[fit],y[fit]);elapsed=time.perf_counter()-start
        calibrator=LogisticRegression(C=1.,max_iter=1000,random_state=42).fit(decision(model,xx[cal]).reshape(-1,1),y[cal])
        before=probabilities(model,None,xx);after=probabilities(model,calibrator,xx)
        threshold,trials=choose_cut(y[cal],after[cal],config['threshold_grid'],config['minimum_calibration_recall'])
        key=f'{name}_seed{seed}'
        models[key]={'model':model,'calibrator':calibrator,'cols':cols,'zero_speaker':name=='no_speaker_mlp'}
        frozen[key]={'threshold':threshold,'threshold_trials':trials,'seed':seed}
        params=(sum(a.size for a in learner.coefs_)+sum(a.size for a in learner.intercepts_)
            if hasattr(learner,'coefs_') else learner.coef_.size+learner.intercept_.size)
        timing.append({'model':key,'fit_seconds':elapsed,'parameters':int(params),
            'iterations':int(learner.n_iter_) if np.isscalar(learner.n_iter_) else int(max(learner.n_iter_))})
        for part in ('fit','calibration','evaluation','internal_eval1','internal_eval2'):
            ids=np.zeros(len(y),bool)
            for r in rows:
                if r['registration']=='same_session' and (r['partition']==part or r['subset']==part):ids[r['start']:r['end']]=True
            for status,p in [('uncalibrated',before),('platt',after)]:
                result_rows.append({'model':key,'partition':part,'calibration':status,**probability_metrics(y[ids],p[ids]),
                    'threshold':threshold,'recall':float(np.mean(p[ids][y[ids]==1]>=threshold)),
                    'false_positive_rate':float(np.mean(p[ids][y[ids]==0]>=threshold))})
        if name=='conditioned_mlp' and seed==config['primary_seed']:primary_prob=after
        print('Trained',key,'seconds',round(elapsed,2),'threshold',threshold,flush=True)
    wx=np.stack([aggregate_features(x[r['start']:r['end']],primary_prob[r['start']:r['end']],r['spans']) for r in rows])
    wy=np.asarray([r['window_label'] for r in rows],int)
    wf=np.asarray([r['partition']=='fit' and r['registration']=='same_session' for r in rows])
    wc=np.asarray([r['partition']=='calibration' and r['registration']=='same_session' for r in rows])
    window_model=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=1000,random_state=42))
    start=time.perf_counter();window_model.fit(wx[wf],wy[wf])
    window_cal=LogisticRegression(C=.1,max_iter=1000,random_state=42).fit(decision(window_model,wx[wc]).reshape(-1,1),wy[wc])
    wp=probabilities(window_model,window_cal,wx)
    cut,trials=choose_cut(wy[wc],wp[wc],config['threshold_grid'],config['minimum_calibration_recall'])
    frozen['window_presence']={'threshold':cut,'threshold_trials':trials}
    models['window_presence']={'model':window_model,'calibrator':window_cal}
    timing.append({'model':'window_presence','fit_seconds':time.perf_counter()-start,'parameters':11,'iterations':int(max(window_model[-1].n_iter_))})
    for part in ('fit','calibration','evaluation','internal_eval1','internal_eval2'):
        ids=np.asarray([r['registration']=='same_session' and (r['partition']==part or r['subset']==part) for r in rows])
        for status,p in [('uncalibrated',probabilities(window_model,None,wx)),('platt',wp)]:
            result_rows.append({'model':'window_presence','partition':part,'calibration':status,
                **probability_metrics(wy[ids],p[ids]),'threshold':cut,
                'recall':float(np.mean(p[ids][wy[ids]==1]>=cut)),
                'false_positive_rate':float(np.mean(p[ids][wy[ids]==0]>=cut))})
    joblib.dump(models,local/'models.joblib')
    if previous is not None and previous['frame'].shape==primary_prob.shape and previous['window'].shape==wp.shape:
        dump_json(public/'retraining_check.json',{'frame_exactly_equal':bool(np.array_equal(previous['frame'],primary_prob)),
            'window_exactly_equal':bool(np.array_equal(previous['window'],wp)),
            'frame_max_absolute_difference':float(np.max(np.abs(previous['frame']-primary_prob))),
            'window_max_absolute_difference':float(np.max(np.abs(previous['window']-wp))),
            'scope':'Previous versus current fixed-seed local model predictions after source audit.'})
    np.savez_compressed(local/'probabilities.npz',frame=primary_prob,window=wp)
    frozen.update(dataset_signature=d['signature'],config_sha256=fingerprint(config),
        models_sha256=file_hash(local/'models.joblib'),primary_model=f"conditioned_mlp_seed{config['primary_seed']}",
        policy='Evaluation data excluded from fitting, calibration, threshold and seed selection. Primary seed fixed in config.')
    dump_json(local/'frozen.json',frozen);dump_json(public/'frozen.json',frozen)
    write_csv(public/'probability_metrics.csv',result_rows);write_csv(public/'training_resources.csv',timing)
    print('Window threshold',cut,flush=True)


def route_wave(extracted,verified,probabilities_,spans,threshold,mode,verified_intervals=None):
    """Route with observable probabilities, preserving original timing."""
    if mode not in ('segment_mlp','segment_router'):raise ValueError(mode)
    probabilities_=np.asarray(probabilities_,dtype=np.float64)
    if len(extracted)!=len(verified) or len(probabilities_)!=len(spans):
        raise ValueError('Mismatched routing inputs')
    if not np.isfinite(probabilities_).all() or np.any((probabilities_<0)|(probabilities_>1)):
        raise ValueError('Expected finite probabilities in [0,1]')
    result=np.zeros_like(extracted);selected=[];fallback=[]
    high=min(.95,threshold+.2)
    for (a,b),p in zip(spans,probabilities_):
        lo,hi=max(0,round(a*16000)),min(len(result),round(b*16000))
        if p<threshold:continue
        use_extracted=mode=='segment_mlp' or p<high
        source=extracted if use_extracted else verified
        result[lo:hi]=source[lo:hi]
        if use_extracted:
            selected.append((a,b))
        elif verified_intervals is not None:
            selected.extend((max(a,c),min(b,d)) for c,d in verified_intervals if min(b,d)>max(a,c))
        elif np.any(source[lo:hi]):
            selected.append((a,b))
        if mode=='segment_router' and p<high:fallback.append((a,b))
    return result,merge_intervals(selected),merge_intervals(fallback)


def materialize(config):
    base,local,public=paths(config);d,x,y,occ=read_dataset(local);frozen=load_json(local/'frozen.json')
    if frozen['dataset_signature']!=d['signature'] or frozen['config_sha256']!=fingerprint(config):
        raise ValueError('Frozen model signature mismatch')
    with np.load(local/'probabilities.npz') as z:fp,wp=z['frame'],z['window']
    tasks=load_json(ROOT/base['results_dir']/'tasks.json')
    lookup={(t['source_id'],t['registration'],t['method']):t for t in tasks}
    threshold=frozen[frozen['primary_model']]['threshold'];window_cut=frozen['window_presence']['threshold']
    pending=[];route_info=[];times=[];audio_dir=local/'audio';audio_dir.mkdir(exist_ok=True)
    for i,r in enumerate(d['rows']):
        key=r['source_id'],r['registration'];p=fp[r['start']:r['end']]
        verified=sf.read(ROOT/lookup[(*key,'wesep_verify')]['audio'],dtype='float32')[0]
        ext=sf.read(ROOT/lookup[(*key,'wesep')]['audio'],dtype='float32')[0]
        accepted=bool(wp[i]>=window_cut);tv=lookup[(*key,'target_vad')]
        retained=sum(b-a for a,b in merge_intervals(tv['retained_intervals']))
        route_info.append({**r,'presence_probability':float(wp[i]),'window_accept':accepted,
            'valid_simple_gate_accept':retained>=.1,'predicted_activity_seconds':float(retained)})
        for mode in ('segment_mlp','segment_router'):
            start=time.perf_counter()
            wave,intervals,fallback=route_wave(ext,verified,p,r['spans'],threshold,mode,lookup[(*key,'wesep_verify')]['retained_intervals'])
            times.append({'method':mode,'seconds':time.perf_counter()-start,'audio_seconds':r['duration']})
            path=audio_dir/f"{r['source_id']}_{r['registration']}_{mode}.wav"
            sf.write(path,wave,16000,subtype='FLOAT')
            pending.append({k:r[k] for k in ('source_id','session','speaker','split','kind','registration','duration','subset')})
            pending[-1].update(id=f"{r['source_id']}__{r['registration']}__{mode}",method=mode,
                audio=path.relative_to(ROOT).as_posix(),retained_intervals=intervals,fallback_intervals=fallback)
    dump_json(local/'route_info.json',route_info);dump_json(local/'tasks.json',pending)
    dump_json(local/'materialization.json',{'frozen_sha256':file_hash(local/'frozen.json'),
        'source_sha256':file_hash(Path(__file__)),'tasks_sha256':file_hash(local/'tasks.json')})
    write_csv(public/'route_materialization_timing.csv',times)
    print('Materialized',len(pending),'tasks',flush=True)


def canonical_batches(unique,batch_size=4):
    """Stable quality groups independent of cache state and dictionary order."""
    if batch_size<1:raise ValueError('Positive batch size required')
    ordered=sorted(unique.items(),key=lambda z:(round(z[1]['duration'],1),z[0]))
    return [ordered[i:i+batch_size] for i in range(0,len(ordered),batch_size)]


def cache_result_if_missing(path,item):
    """Keep each content-keyed ASR result immutable across complete-batch replay."""
    if Path(path).exists():return False
    dump_json(path,item)
    return True


def infer(config,limit=None):
    base,local,public=paths(config)
    from scripts.target_benchmark.run import audio_key
    model=ROOT/'models/qwen3-asr-0.6b-hf'
    model_hashes={p.name:file_hash(p) for p in sorted(model.iterdir()) if p.is_file() and p.suffix in ('.safetensors','.json','.jinja')}
    sources={n:file_hash(ROOT/n) for n in ('deployment/asr_engine.py','deployment/chunking.py','scripts/compare_audio.py')}
    signature=fingerprint({'model':model_hashes,'config':base['asr'],'engine':sources,'batch_size':4,'stage2_inference_version':1})
    tasks=load_json(local/'tasks.json');cache=local/'asr_cache';cache.mkdir(exist_ok=True)
    keys={};unique={}
    for t in tasks:
        key=audio_key(ROOT/t['audio'],signature);keys[t['id']]=key;unique.setdefault(key,t)
    # Exact unchanged waveforms share the frozen baseline result after checking assets.
    baseline_index=load_json(ROOT/base['results_dir']/'asr_index.json')
    reuse_count=0;different_count=0
    baseline_signature=fingerprint({'model':model_hashes,'config':base['asr'],'language':'Chinese','context':'',
        'precision':'fp16','engine_sources':sources,'batch_size':4})
    compatible=(baseline_index['model_sha256']==model_hashes and baseline_index['engine_source_sha256']==sources
        and baseline_index['batch_size']==4 and baseline_signature==baseline_index['signature'])
    if compatible:
        for key,t in unique.items():
            old_key=audio_key(ROOT/t['audio'],baseline_index['signature'])
            old_path=ROOT/base['results_dir']/'asr_cache'/f'{old_key}.json'
            target=cache/f'{key}.json'
            if not old_path.exists():continue
            old=load_json(old_path);previous=load_json(target) if target.exists() else None
            different=(previous.get('prior_output_different',False) if previous and previous.get('provenance')=='baseline_exact_waveform'
                else bool(previous and previous['result']['text']!=old['result']['text']))
            dump_json(target,{'signature':signature,'result':old['result'],'batch':old['batch'],
                'provenance':'baseline_exact_waveform','baseline_key':old_key,'prior_output_different':different})
            reuse_count+=1;different_count+=int(different)
    # Groups are fixed before filtering cached items, preserving padding on resume.
    groups=canonical_batches(unique)
    pending_groups=[g for g in groups if any(not (cache/f'{k}.json').exists() for k,t in g)]
    if limit:pending_groups=pending_groups[:max(1,(limit+3)//4)]
    pending=[(k,t) for g in pending_groups for k,t in g if not (cache/f'{k}.json').exists()]
    dump_json(public/'exact_waveform_cache_audit.json',{'compatible_baseline_assets':compatible,
        'unique_matching_baseline_waveforms':reuse_count,'prior_independent_outputs_different':different_count,
        'policy':'Exact waveform baseline cache reuse after model/source/batch checks. Changed audio has fresh ASR. Canonical full groups preserve batch composition across cache resumes.',
        'interpretation':'Independent reruns of unchanged signals showed output variation. Shared frozen hypotheses remove this variation from identical-input comparisons.'})
    print('ASR tasks',len(tasks),'unique',len(unique),'pending',len(pending),'baseline reused',reuse_count,flush=True)
    if pending:
        import torch
        from deployment.asr_engine import ASREngine
        torch.set_num_threads(4);torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
        engine=ASREngine(root=ROOT,attention=base['asr']['attention'],max_new_tokens=base['asr']['max_new_tokens'],
            chunk_mode=base['asr']['chunk_mode'],chunk_seconds=base['asr']['chunk_seconds'],chunk_overlap_seconds=base['asr']['chunk_overlap_seconds'])
        torch.cuda.synchronize();load_time=time.perf_counter()-start
        engine.transcribe_batch([sf.read(ROOT/pending_groups[0][0][1]['audio'],dtype='float32')[0]],['Chinese'],[''])
        batches=[];run_start=time.perf_counter()
        for group_index,group in enumerate(pending_groups):
            offset=group_index*4
            waves=[sf.read(ROOT/t['audio'],dtype='float32')[0] for _,t in group]
            torch.cuda.synchronize();start=time.perf_counter()
            results=engine.transcribe_batch(waves,['Chinese']*len(waves),['']*len(waves))
            torch.cuda.synchronize();seconds=time.perf_counter()-start
            batch={'inference_seconds':seconds,'batch_size':len(group),'audio_seconds':sum(len(w)/16000 for w in waves)}
            batches.append(batch)
            for (key,t),result in zip(group,results):
                existing=cache/f'{key}.json'
                cache_result_if_missing(existing,{'signature':signature,'result':result,'batch':batch,'provenance':'stage2_fresh_inference'})
            if offset%40==0:print('ASR groups',group_index+1,'/',len(pending_groups),'elapsed',round(time.perf_counter()-run_start,1),flush=True)
        run={'signature':signature,'model_load_seconds':load_time,'batches':batches,
            'peak_allocated_mb':torch.cuda.max_memory_allocated()/2**20,'peak_reserved_mb':torch.cuda.max_memory_reserved()/2**20,
            'gpu':torch.cuda.get_device_name(0),'runtime':platform.platform(),'python':platform.python_version(),
            'versions':{n:importlib.metadata.version(n) for n in ('torch','transformers','numpy','scikit-learn','soundfile')},
            'fresh_unique_inputs':len(pending),'inferred_waveforms_including_cached_context':sum(len(g) for g in pending_groups),'run_wall_seconds':time.perf_counter()-run_start}
        dump_json(local/f"asr_run_{time.time_ns()}.json",run)
    outputs=[];missing=0
    for t in tasks:
        path=cache/f"{keys[t['id']]}.json"
        if not path.exists():missing+=1;continue
        item=load_json(path)
        outputs.append({**t,'prediction':item['result']['text'],'token_cap_hit':item['result'].get('token_cap_hit',False),'batch_timing':item['batch'],'cache_key':keys[t['id']]})
    dump_json(local/'predictions.json',outputs)
    dump_json(public/'inference_coverage.json',{'tasks':len(tasks),'scored_predictions':len(outputs),'missing':missing,
        'unique_inputs':len(unique),'exact_baseline_waveforms_reused':reuse_count,'signature':signature,'source_models_sha256':model_hashes,'engine_sha256':sources})
    print('Predictions',len(outputs),'missing',missing,flush=True)


def score_row(t,text,example):
    row={k:t[k] for k in ('source_id','session','speaker','split','kind','registration','duration','method')}
    row['subset']=subset(t['speaker']);row['hypothesis_units']=len(canonical(text))
    row.update(edit_counts(canonical(example['reference']),canonical(text)))
    row['token_cap_hit']=bool(t.get('token_cap_hit',False))
    row['speaker_pair']={'internal_eval1':'P0181+P0182','internal_eval2':'P0111+P0112','development':'P0247+P0248'}[row['subset']]
    if t['registration']=='wrong_speaker':
        c=edit_counts(canonical(example['competitor_reference']),canonical(text))
        row['registered_reference_units']=c['reference_units'];row['registered_errors']=c['errors']
    else:row['registered_reference_units']=None;row['registered_errors']=None
    return row


def report(config):
    base,local,public=paths(config);d,x,y,occ=read_dataset(local)
    examples={e['id']:e for e in load_json(ROOT/base['data_dir']/'examples.json')}
    old=load_json(ROOT/base['results_dir']/'predictions.json')
    predictions={(p['source_id'],p['registration'],p['method']):p for p in old}
    rows=[];texts={};intervals={}
    methods=('raw','target_vad','wesep','wesep_verify','nearfield','oracle_activity')
    for p in old:
        if p['method'] not in methods:continue
        rows.append(score_row(p,p['prediction'],examples[p['source_id']]))
        key=p['source_id'],p['registration'],p['method'];texts[key]=p['prediction'];intervals[key]=p['retained_intervals']
    for r in load_json(local/'route_info.json'):
        for name,accept in [('valid_simple_gate',r['valid_simple_gate_accept']),('calibrated_window',r['window_accept'])]:
            p=predictions[(r['source_id'],r['registration'],'wesep_verify')];text=p['prediction'] if accept else ''
            rows.append(score_row({**p,'method':name},text,examples[p['source_id']]))
            key=p['source_id'],p['registration'],name;texts[key]=text;intervals[key]=p['retained_intervals'] if accept else []
    fresh=load_json(local/'predictions.json') if (local/'predictions.json').exists() else []
    expected=len(load_json(local/'tasks.json'))
    if len(fresh)!=expected:raise ValueError(f'Complete ASR required before report, {len(fresh)}/{expected}')
    gain_predictions=local/'gain_baseline'/'predictions.json'
    extra=load_json(gain_predictions) if gain_predictions.exists() else []
    if gain_predictions.exists() and len(extra)!=len(load_json(local/'gain_baseline'/'tasks.json')):
        raise ValueError('Complete gain-baseline ASR required')
    for p in fresh+extra:
        rows.append(score_row(p,p['prediction'],examples[p['source_id']]))
        key=p['source_id'],p['registration'],p['method'];texts[key]=p['prediction'];intervals[key]=p['retained_intervals']
    write_csv(public/'per_task_metrics.csv',rows)
    groups=defaultdict(list)
    for row in rows:
        for group in set((row['split'],row['subset'])):
            groups[(group,row['kind'],row['registration'],row['method'])].append(row)
    summary=[]
    for (part,kind,reg,method),values in sorted(groups.items()):
        result={'partition':part,'kind':kind,'registration':reg,'method':method,**metrics(values)}
        ref=sum(v['registered_reference_units'] or 0 for v in values)
        result['registered_speaker_cer']=sum(v['registered_errors'] or 0 for v in values)/ref if ref else None
        summary.append(result)
    write_csv(public/'summary.csv',summary)
    bootstrap=[]
    for method in ('valid_simple_gate','calibrated_window','segment_mlp','segment_router'):
        a=groups[('evaluation','conversation','same_session','wesep_verify')]
        b=groups[('evaluation','conversation','same_session',method)]
        for cluster in ('session','speaker_pair'):
            for seed in config['bootstrap_seeds']:
                bootstrap.append({'method':method,'baseline':'wesep_verify','seed':seed,
                    **paired_bootstrap(a,b,cluster,base['bootstrap_replicates'],seed),
                    'direction':'candidate minus wesep_verify, negative favors candidate'})
    dump_json(public/'paired_bootstrap.json',bootstrap)
    utterances=[];strata_groups=defaultdict(list);feature_cache={}
    for row in rows:
        if row['kind']!='conversation' or row['method'] in ('raw','nearfield','oracle_activity'):continue
        e=examples[row['source_id']]
        if e['id'] not in feature_cache:feature_cache[e['id']]=utterance_features(e)
        features=feature_cache[e['id']];key=row['source_id'],row['registration'],row['method']
        assigned=attribute_sd(e,texts[key],features)
        base_key=row['source_id'],row['registration'],'wesep_verify'
        if base_key not in texts:continue
        baseline=attribute_sd(e,texts[base_key],features)
        for f,a,b in zip(features,assigned,baseline):
            retained=intersection_seconds(intervals[key],f['start'],f['end'])/max(f['duration'],1e-9)
            u={**f,'method':row['method'],'registration':row['registration'],
                'substitutions':a['substitutions'],'deletions':a['deletions'],
                'baseline_sd':b['substitutions']+b['deletions'],'retained_time_fraction':retained}
            utterances.append(u)
            labels=['all','energy_le_minus10db' if f['relative_to_enrollment_db']<=-10 else 'energy_gt_minus10db',
                'short_le1s' if f['duration']<=1 else 'long_gt1s','overlap' if f['overlap_fraction']>0 else 'no_overlap',
                'boundary_le300ms' if f['boundary_within_300ms'] else 'away_from_boundary']
            for label in labels:strata_groups[(row['split'],row['method'],row['registration'],label)].append(u)
    write_csv(public/'utterance_metrics.csv',utterances)
    strata=[]
    for (part,method,reg,label),v in sorted(strata_groups.items()):
        chars=sum(u['characters'] for u in v);sd=sum(u['substitutions']+u['deletions'] for u in v);bsd=sum(u['baseline_sd'] for u in v)
        strata.append({'split':part,'method':method,'registration':reg,'stratum':label,'utterances':len(v),'characters':chars,
            'substitutions':sum(u['substitutions'] for u in v),'deletions':sum(u['deletions'] for u in v),
            'sd_per_100_chars':100*sd/chars if chars else None,'delta_sd_per_100_chars':100*(sd-bsd)/chars if chars else None,
            'zero_retained_utterances':sum(u['retained_time_fraction']==0 for u in v)})
    write_csv(public/'failure_strata.csv',strata)
    resources=resource_report(config,d,x,local,public);frozen=load_json(local/'frozen.json');coverage=load_json(public/'inference_coverage.json')
    dump_json(public/'report.json',{'stage':2,'complete':coverage['missing']==0,'summary':summary,
        'frozen_models_sha256':frozen['models_sha256'],'resources':resources,
        'core_routed_tasks':len(fresh),'additional_gain_baseline_tasks':len(extra),
        'correction':'Stage-1 60.86% gate CER withdrawn. Routing used target annotation overlap. Valid gate uses predicted interval union duration only.',
        'limitations':['Two development identities and two evaluation speaker pairs.',
            'Internal evaluation subsets originate from official Dev.',
            'Three training seeds assess activity probabilities. ASR routes use configured primary seed 42.',
            'Offline 2-second embedding context. Streaming latency pending.',
            'Nearfield acoustic scores require alignment and channel validation.'],
        'renting_decision':'CPU training and RTX 4060 Ti 8 GB inference suffice here. Rental deferred pending stronger generalization evidence.'})
    lines=['# Stage 2 local target-presence and routing experiments','',
        'Routing uses observable audio features and frozen probabilities. Annotations enter training labels and offline scoring.',
        '', '## Corrections','',
        'The earlier Stage-1 60.86% evaluation gate CER is withdrawn. The corrected gate uses the actual union duration of predicted target-VAD intervals. See the correction note.',
        '', '## Evaluation conversation results','',
        '| Method | Internal subset | CER | S | D | I |','|---|---|---:|---:|---:|---:|']
    for r in summary:
        if r['partition'] in ('evaluation','internal_eval1','internal_eval2') and r['kind']=='conversation' and r['registration']=='same_session':
            lines.append(f"| {r['method']} | {r['partition']} | {100*r['cer']:.2f}% | {r['substitutions']} | {r['deletions']} | {r['insertions']} |")
    lines+=['','## Protocol and compute','',
        'Development fitting uses sessions 001/011/018 and calibration uses 002/012/013. The activity MLP has 16 hidden units. Calibration labels select thresholds. Seeds 42/43/44 assess training sensitivity. ASR uses seed 42.',
        '', 'The internal evaluation subsets contain four unseen identities. Each subset shares recordings within its speaker pair. Bootstrap results use session and pair clusters with five bootstrap seeds.',
        '', 'Segment routing uses fresh ASR. Full-window choices reuse exact cached hypotheses. CPU timing excludes cached ECAPA and WeSep extraction. GPU batch timing describes throughput.',
        '', '## Remaining submission work','',
        'Expand independent identities and external acoustic conditions. Validate reference delay and channel response. Compare a second extraction model. Prepare manuscript and submission files after these studies.',
        '', 'GPU rental remains deferred. Local CPU training and 8 GB GPU inference cover this experiment.']
    (public/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('REPORT COMPLETE',flush=True)
    for r in summary:
        if r['partition']=='evaluation' and r['kind']=='conversation' and r['registration']=='same_session':print(r['method'],r['cer'],flush=True)


def resource_report(config,d,x,local,public):
    import joblib
    models=joblib.load(local/'models.joblib');frozen=load_json(local/'frozen.json')
    model=models[frozen['primary_model']];window=models['window_presence'];times=[]
    for _ in range(2):probabilities(model['model'],model['calibrator'],x[:50])
    for r in d['rows']:
        xx=x[r['start']:r['end']]
        for _ in range(3):
            start=time.perf_counter();p=probabilities(model['model'],model['calibrator'],xx)
            wx=aggregate_features(xx,p,r['spans']);probabilities(window['model'],window['calibrator'],wx.reshape(1,-1))
            times.append(time.perf_counter()-start)
    result={'cpu_probability_pipeline':{'p50_ms':float(np.percentile(times,50)*1000),
        'p95_ms':float(np.percentile(times,95)*1000),'observations':len(times),
        'scope':'CPU activity MLP, Platt, pooling, window logistic and Platt. Excludes disk, ECAPA, WeSep and ASR.'}}
    runs=[load_json(p) for p in sorted(local.glob('asr_run_*.json'))]
    if runs:
        batches=[b for r in runs for b in r['batches']]
        result['asr']={'batch_p50_seconds':float(np.percentile([b['inference_seconds'] for b in batches],50)),
            'batch_p95_seconds':float(np.percentile([b['inference_seconds'] for b in batches],95)),
            'rtf':sum(b['inference_seconds'] for b in batches)/sum(b['audio_seconds'] for b in batches),
            'peak_allocated_mb':max(r['peak_allocated_mb'] for r in runs),'peak_reserved_mb':max(r['peak_reserved_mb'] for r in runs),
            'fresh_unique_inputs':sum(r['fresh_unique_inputs'] for r in runs),'gpu':runs[-1]['gpu'],
            'interpretation':'Warm batch inference throughput, batch size up to 4. Single-request end-to-end timing pending.'}
    dump_json(public/'resources.json',result)
    return result


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('step',choices=['prepare','train','materialize','infer','report','all'])
    ap.add_argument('--config',type=Path,default=ROOT/'configs/target_speaker_stage2.json')
    ap.add_argument('--limit',type=int)
    args=ap.parse_args();config=load_json(args.config)
    for step in (['prepare','train','materialize','infer','report'] if args.step=='all' else [args.step]):
        print('STAGE2',step,flush=True)
        if step=='infer':infer(config,args.limit)
        else:globals()[step](config)

if __name__=='__main__':main()
