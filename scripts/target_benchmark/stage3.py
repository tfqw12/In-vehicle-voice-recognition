"""Three-seed conservative routing with development-only policy selection."""
from __future__ import annotations
import argparse
from collections import defaultdict
import hashlib
import importlib.metadata
from pathlib import Path
import time
import warnings
import numpy as np
import soundfile as sf
from scripts.target_benchmark.protocol import (load_json,dump_json,file_hash,fingerprint,
    mask_audio,merge_intervals,intersection_seconds)
from scripts.target_benchmark.stage2 import (ROOT,paths,read_dataset,validate_split,
    aggregate_features,probability_metrics,choose_cut,score_row,infer as cached_infer)
from scripts.target_benchmark.analyze import (metrics,write_csv,paired_bootstrap,
    utterance_features,attribute_sd)


def inputs(c):
    base,local,public=paths(c)
    c2=load_json(ROOT/c['stage2_config'])
    d,x,y,occ=read_dataset(ROOT/c2['local_dir'])
    return base,local,public,d,x,y


def row_mask(rows,n,part):
    m=np.zeros(n,bool)
    for r in rows:
        if r['registration']=='same_session' and r['partition']==part:
            m[r['start']:r['end']]=True
    return m


def p1(model,x):
    return model.predict_proba(x)[:,1]


def train(c):
    import joblib
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.neural_network import MLPClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    base,local,public,d,x,y=inputs(c);rows=d['rows']
    validate_split(c,load_json(ROOT/base['data_dir']/'examples.json'))
    fit=row_mask(rows,len(y),'fit');cal=row_mask(rows,len(y),'calibration')
    wf=np.array([r['partition']=='fit' and r['registration']=='same_session' for r in rows])
    wc=np.array([r['partition']=='calibration' and r['registration']=='same_session' for r in rows])
    wy=np.array([r['window_label'] for r in rows],int)
    models={};arrays={};resources=[];prob=[];policies={}
    for seed in c['training_seeds']:
        start=time.perf_counter()
        head=MLPClassifier(hidden_layer_sizes=(c['hidden_units'],),alpha=c['alpha'],
            max_iter=c['max_iter'],tol=c['tol'],n_iter_no_change=c['n_iter_no_change'],
            random_state=seed,early_stopping=False)
        model=make_pipeline(StandardScaler(),head)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always');model.fit(x[fit],y[fit])
        fp=p1(model,x)
        wx=np.stack([aggregate_features(x[r['start']:r['end']],fp[r['start']:r['end']],r['spans']) for r in rows])
        window=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=2000,random_state=seed))
        window.fit(wx[wf],wy[wf]);wp=p1(window,wx)
        models[str(seed)]={'activity':model,'window':window}
        arrays['frame_'+str(seed)]=fp;arrays['window_'+str(seed)]=wp
        cuts={0.}
        trials=[]
        for recall in c['window_minimum_recalls']:
            cut,tt=choose_cut(wy[wc],wp[wc],c['window_threshold_grid'],recall)
            cuts.add(float(cut));trials.append({'minimum_recall':recall,'cut':cut,'trials':tt})
        policies[str(seed)]=[{'window_cut':w,'segment_cut':s} for w in sorted(cuts) for s in c['segment_probability_cuts']]
        resources.append({'seed':seed,'fit_seconds':time.perf_counter()-start,
            'iterations':int(head.n_iter_),'max_iter':c['max_iter'],
            'converged':bool(head.n_iter_<c['max_iter'] and not any(issubclass(w.category,ConvergenceWarning) for w in caught)),
            'warnings':[str(w.message) for w in caught],
            'parameters':int(sum(a.size for a in head.coefs_+head.intercepts_)+11),
            'window_trials':trials,'final_loss':float(head.loss_),
            'loss_last_10':[float(v) for v in head.loss_curve_[-10:]]})
        for part in ('fit','calibration','evaluation','internal_eval1','internal_eval2'):
            fm=np.zeros(len(y),bool)
            wm=np.array([r['registration']=='same_session' and (r['partition']==part or r['subset']==part) for r in rows])
            for i in np.flatnonzero(wm):fm[rows[i]['start']:rows[i]['end']]=True
            for level,yy,pp,mm in [('activity',y,fp,fm),('window',wy,wp,wm)]:
                prob.append({'seed':seed,'level':level,'partition':part,**probability_metrics(yy[mm],pp[mm])})
        print('TRAIN',seed,'iterations',head.n_iter_,'seconds',round(resources[-1]['fit_seconds'],2),flush=True)
    joblib.dump(models,local/'models.joblib');np.savez_compressed(local/'probabilities.npz',**arrays)
    meta={'config_sha256':fingerprint(c),'dataset_signature':d['signature'],
        'frames_sha256':file_hash(ROOT/load_json(ROOT/c['stage2_config'])['local_dir']/'frames.npz'),
        'models_sha256':file_hash(local/'models.joblib'),'probabilities_sha256':file_hash(local/'probabilities.npz'),'policies':policies,
        'versions':{n:importlib.metadata.version(n) for n in ('numpy','scikit-learn','joblib')},
        'source_sha256':file_hash(Path(__file__)),
        'selection_scope':'Calibration sessions only. Evaluation was inspected in earlier stages.'}
    dump_json(local/'training.json',meta);dump_json(public/'training.json',meta)
    dump_json(public/'training_resources.json',resources);write_csv(public/'probability_metrics.csv',prob)


def conservative_intervals(kept,spans,p,x,segment_cut,c):
    """Only subtract sustained negative evidence from already verified intervals."""
    spans=np.asarray(spans,float);p=np.asarray(p,float);x=np.asarray(x)
    if len(spans)!=len(p) or len(x)!=len(p):raise ValueError('Mismatched frame count')
    if not np.isfinite(p).all() or np.any((p<0)|(p>1)):raise ValueError('Invalid probabilities')
    negative=(p<segment_cut)&(x[:,0]<c['segment_max_cosine'])&(x[:,1]<c['segment_max_cosine'])&(x[:,10]>.5)
    runs=merge_intervals([list(ab) for ab,n in zip(spans,negative) if n])
    margin=c['protected_margin_seconds']
    suppressed=[(a+margin,b-margin) for a,b in runs if b-a>=c['minimum_negative_run_seconds'] and b-a>2*margin]
    remaining=[]
    for a,b in merge_intervals(kept):
        pieces=[(a,b)]
        for lo,hi in suppressed:
            nxt=[]
            for l,h in pieces:
                if hi<=l or lo>=h:nxt.append((l,h));continue
                if l<lo:nxt.append((l,lo))
                if h>hi:nxt.append((hi,h))
            pieces=nxt
        remaining.extend(pieces)
    return merge_intervals(remaining)


def policy_key(p):
    return 'w'+format(p['window_cut'],'.4g')+'_s'+format(p['segment_cut'],'.4g')


def check_frozen(c,local,d):
    meta=load_json(local/'training.json')
    if meta['config_sha256']!=fingerprint(c) or meta['dataset_signature']!=d['signature']:
        raise ValueError('Training provenance mismatch')
    if meta['models_sha256']!=file_hash(local/'models.joblib'):raise ValueError('Model hash changed')
    if meta['probabilities_sha256']!=file_hash(local/'probabilities.npz'):raise ValueError('Probability file changed')
    c2=load_json(ROOT/c['stage2_config'])
    if meta['frames_sha256']!=file_hash(ROOT/c2['local_dir']/'frames.npz'):raise ValueError('Feature data changed')
    if meta['source_sha256']!=file_hash(Path(__file__)):raise ValueError('Source changed after training. Retrain with the audited source.')
    return meta


def materialize(c,phase):
    base,local,public,d,x,y=inputs(c);meta=check_frozen(c,local,d)
    base_tasks=load_json(ROOT/base['results_dir']/'tasks.json')
    lookup={(t['source_id'],t['registration'],t['method']):t for t in base_tasks}
    if phase=='evaluation':
        selected=load_json(local/'selected.json')
        if selected['training_sha256']!=file_hash(local/'training.json'):raise ValueError('Selection provenance mismatch')
        if selected['config_sha256']!=fingerprint(c):raise ValueError('Selection config mismatch')
    audio_dir=local/'audio';audio_dir.mkdir(exist_ok=True)
    arrays=np.load(local/'probabilities.npz');tasks=[];times=[]
    for i,r in enumerate(d['rows']):
        if phase=='calibration' and not (r['partition']=='calibration' and r['registration']=='same_session'):continue
        if phase=='evaluation' and r['partition']!='evaluation':continue
        parent=lookup[(r['source_id'],r['registration'],'wesep_verify')]
        wave,rate=sf.read(ROOT/parent['audio'],dtype='float32')
        if rate!=16000:raise ValueError('Expected 16 kHz')
        for seed in c['training_seeds']:
            fp=arrays['frame_'+str(seed)][r['start']:r['end']];wp=float(arrays['window_'+str(seed)][i])
            if phase=='calibration':specs=[('trial_'+policy_key(p),p) for p in meta['policies'][str(seed)]]
            else:
                p=selected['seeds'][str(seed)]['policy']
                specs=[('combined',p),('window_only',dict(p,segment_cut=0)),('segment_only',dict(p,window_cut=0))]
            for name,policy in specs:
                start=time.perf_counter();accepted=wp>=policy['window_cut']
                kept=conservative_intervals(parent['retained_intervals'],r['spans'],fp,x[r['start']:r['end']],policy['segment_cut'],c) if accepted else []
                routed=mask_audio(wave,kept)
                zero=not bool(np.any(routed));unchanged=bool(np.array_equal(routed,wave))
                if unchanged:path=ROOT/parent['audio']
                else:
                    key=hashlib.sha256(routed.astype('<f4').tobytes()).hexdigest()
                    path=audio_dir/(key+'.wav')
                    if not path.exists():sf.write(path,routed,16000,subtype='FLOAT')
                task={k:r[k] for k in ('source_id','session','speaker','split','kind','registration','duration','subset')}
                task.update(id=r['source_id']+'__'+r['registration']+'__seed'+str(seed)+'__'+name,
                    method='stage3_'+name+'_seed'+str(seed),seed=seed,variant=name,policy=policy,
                    audio=path.relative_to(ROOT).as_posix(),retained_intervals=kept,
                    zero_guard=zero,unchanged=unchanged,window_probability=wp,window_accept=bool(accepted))
                tasks.append(task);times.append({'seed':seed,'variant':name,'seconds':time.perf_counter()-start})
    arrays.close()
    dump_json(local/('route_tasks_'+phase+'.json'),tasks)
    dump_json(local/'tasks.json',[t for t in tasks if not t['zero_guard']])
    dump_json(public/('materialization_'+phase+'.json'),{'phase':phase,'tasks':len(tasks),
        'nonzero_tasks':sum(not t['zero_guard'] for t in tasks),'zero_guard_tasks':sum(t['zero_guard'] for t in tasks),
        'unchanged_tasks':sum(t['unchanged'] for t in tasks),'source_sha256':file_hash(Path(__file__)),
        'training_sha256':file_hash(local/'training.json'),
        'selection_sha256':file_hash(local/'selected.json') if phase=='evaluation' else None,
        'scope':'Inference decisions use audio-derived features and frozen heads only.'})
    print('MATERIALIZE',phase,len(tasks),'nonzero',sum(not t['zero_guard'] for t in tasks),flush=True)


def infer_phase(c,phase):
    base,local,public,d,x,y=inputs(c);check_frozen(c,local,d)
    tasks=load_json(local/('route_tasks_'+phase+'.json'))
    dump_json(local/'tasks.json',[t for t in tasks if not t['zero_guard']])
    cached_infer(c)
    found={p['id']:p for p in load_json(local/'predictions.json')}
    result=[]
    for t in tasks:
        if t['zero_guard']:result.append(dict(t,prediction='',token_cap_hit=False,provenance='exact_zero_guard'))
        elif t['id'] in found:result.append(found[t['id']])
        else:raise ValueError('Incomplete ASR '+t['id'])
    dump_json(local/('predictions_'+phase+'.json'),result)
    for name in ('inference_coverage','exact_waveform_cache_audit'):
        dump_json(public/(name+'_'+phase+'.json'),load_json(public/(name+'.json')))
    print('INFER COMPLETE',phase,len(result),flush=True)


def risk_components(rows,c):
    conv=metrics([r for r in rows if r['kind']=='conversation'])
    rates={kind:metrics([r for r in rows if r['kind']==kind])['empty_ref_nonempty_output_rate'] for kind in ('target_absent','synthetic_silence')}
    # Historical task kind uses 'absent' in some versions. Require observed controls.
    if rates['target_absent'] is None:
        rates['target_absent']=metrics([r for r in rows if r['kind']=='absent'])['empty_ref_nonempty_output_rate']
    if any(v is None for v in rates.values()):raise ValueError('Missing calibration controls')
    return {'cer':conv['cer'],'absent_nonempty':rates['target_absent'],'silence_nonempty':rates['synthetic_silence'],
        'objective':conv['cer']+c['absent_rate_weight']*rates['target_absent']+c['silence_rate_weight']*rates['synthetic_silence']}


def select(c):
    base,local,public,d,x,y=inputs(c);check_frozen(c,local,d)
    examples={e['id']:e for e in load_json(ROOT/base['data_dir']/'examples.json')}
    baseline=[p for p in load_json(ROOT/base['results_dir']/'predictions.json') if p['method']=='wesep_verify' and p['session'] in c['calibration_sessions'] and p['registration']=='same_session']
    baseline_rows=[score_row(p,p['prediction'],examples[p['source_id']]) for p in baseline]
    baseline_risk=risk_components(baseline_rows,c);groups=defaultdict(list);trials=[];chosen={}
    preds=load_json(local/'predictions_calibration.json')
    for p in preds:
        if p['session'] not in c['calibration_sessions'] or p['registration']!='same_session':raise ValueError('Selection requires calibration-only predictions')
        groups[(p['seed'],p['variant'])].append(p)
    for (seed,name),pp in sorted(groups.items()):
        rr=risk_components([score_row(p,p['prediction'],examples[p['source_id']]) for p in pp],c)
        p=pp[0]['policy'];trials.append({'seed':seed,'variant':name,**p,**rr,
            'feasible':rr['cer']<=baseline_risk['cer']+c['maximum_calibration_cer_increase']})
    for seed in c['training_seeds']:
        feasible=[t for t in trials if t['seed']==seed and t['feasible']]
        if not feasible:raise ValueError('Expected baseline-preserving feasible candidate')
        best=min(feasible,key=lambda t:(t['objective'],t['segment_cut'],t['window_cut']))
        chosen[str(seed)]={'policy':{k:best[k] for k in ('window_cut','segment_cut')},'calibration_metrics':best}
        print('SELECT',seed,chosen[str(seed)],flush=True)
    out={'seeds':chosen,'baseline_calibration':baseline_risk,'training_sha256':file_hash(local/'training.json'),
        'config_sha256':fingerprint(c),'calibration_predictions_sha256':file_hash(local/'predictions_calibration.json'),
        'policy':'Frozen before evaluation materialization. Evaluation labels and transcripts excluded.'}
    dump_json(local/'selected.json',out);dump_json(public/'selected.json',out);write_csv(public/'selection_trials.csv',trials)


def report(c):
    base,local,public,d,x,y=inputs(c);check_frozen(c,local,d)
    examples={e['id']:e for e in load_json(ROOT/base['data_dir']/'examples.json')}
    old=[p for p in load_json(ROOT/base['results_dir']/'predictions.json') if p['method'] in ('raw','wesep','wesep_verify','nearfield','target_vad') and p['split']=='evaluation']
    fresh=load_json(local/'predictions_evaluation.json')
    if len(fresh)!=len(load_json(local/'route_tasks_evaluation.json')):raise ValueError('Incomplete evaluation')
    rows=[];groups=defaultdict(list)
    for p in old+fresh:
        r=score_row(p,p['prediction'],examples[p['source_id']]);r['training_seed']=p.get('seed');r['variant']=p.get('variant','baseline');rows.append(r)
        for part in ('evaluation',r['subset']):groups[(part,r['kind'],r['registration'],r['method'])].append(r)
    summary=[]
    for (part,kind,reg,method),rr in sorted(groups.items()):
        refs=sum(r['registered_reference_units'] or 0 for r in rr)
        summary.append({'partition':part,'kind':kind,'registration':reg,'method':method,**metrics(rr),
            'registered_speaker_cer':sum(r['registered_errors'] or 0 for r in rr)/refs if refs else None})
    write_csv(public/'per_task_metrics.csv',rows);write_csv(public/'summary.csv',summary)
    boot=[]
    a=groups[('evaluation','conversation','same_session','wesep_verify')]
    for seed in c['training_seeds']:
        for variant in ('combined','window_only','segment_only'):
            name='stage3_'+variant+'_seed'+str(seed);b=groups[('evaluation','conversation','same_session',name)]
            for bs in c['bootstrap_seeds']:
                z=paired_bootstrap(a,b,'session',base['bootstrap_replicates'],bs);z['direction']='candidate minus wesep_verify, negative favors candidate'
                boot.append({'training_seed':seed,'variant':variant,'bootstrap_seed':bs,**z})
    dump_json(public/'paired_bootstrap.json',boot)
    seed_rows=[]
    for seed in c['training_seeds']:
        name='stage3_combined_seed'+str(seed)
        rr=[r for r in rows if r['method']==name and r['registration']=='same_session']
        rc=risk_components(rr,c)
        seed_rows.append({'seed':seed,**rc,'cer_delta':rc['cer']-metrics(a)['cer'],
            'eval1_cer':metrics(groups[('internal_eval1','conversation','same_session',name)])['cer'],
            'eval2_cer':metrics(groups[('internal_eval2','conversation','same_session',name)])['cer']})
    write_csv(public/'training_seed_sensitivity.csv',seed_rows)
    resources=load_json(public/'training_resources.json');base_risk=risk_components([r for r in rows if r['method']=='wesep_verify' and r['registration']=='same_session'],c)
    primary=next(r for r in seed_rows if r['seed']==c['primary_seed'])
    primary_boot=next(r for r in boot if r['training_seed']==c['primary_seed'] and r['variant']=='combined' and r['bootstrap_seed']==c['bootstrap_seeds'][0])
    pair_bases={p:metrics(groups[(p,'conversation','same_session','wesep_verify')])['cer'] for p in ('internal_eval1','internal_eval2')}
    checks={'all_models_converged':all(r['converged'] for r in resources),
        'seed_cer_range_within_limit':np.ptp([r['cer'] for r in seed_rows])<=c['seed_stability_max_cer_range'],
        'mean_cer_improvement':base_risk['cer']-np.mean([r['cer'] for r in seed_rows])>=c['minimum_mean_cer_improvement'],
        'primary_both_pairs_improve':primary['eval1_cer']<pair_bases['internal_eval1'] and primary['eval2_cer']<pair_bases['internal_eval2'],
        'primary_session_ci_below_zero':primary_boot['ci95'][1]<0,
        'absent_relative_reduction':np.mean([r['absent_nonempty'] for r in seed_rows])<=base_risk['absent_nonempty']*(1-c['minimum_absent_relative_reduction']),
        'silence_no_increase':all(r['silence_nonempty']<=base_risk['silence_nonempty'] for r in seed_rows)}
    decision={'checks':{k:bool(v) for k,v in checks.items()},'local_effectiveness_screen_passed':bool(all(checks.values())),
        'baseline':base_risk,'seed_results':seed_rows,'mean_cer':float(np.mean([r['cer'] for r in seed_rows])),
        'sample_sd_cer':float(np.std([r['cer'] for r in seed_rows],ddof=1)),
        'cer_range':float(np.ptp([r['cer'] for r in seed_rows])),
        'rental':'Deferred. Local CPU and 8 GB GPU cover the measured experiment.',
        'manuscript':'Prepare evidence outline and methods. Confirmatory external validation and remaining controls are pending.',
        'scope':c['scope']}
    dump_json(public/'decision.json',decision)
    diagnostics(c,examples,old,fresh,public)
    print('DECISION',decision,flush=True)


def diagnostics(c,examples,old,fresh,public):
    from scripts.target_benchmark.stage3_analysis import diagnostics as run_diagnostics
    run_diagnostics(c,examples,old,fresh,public)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    steps=['train','materialize-calibration','infer-calibration','select','materialize-evaluation','infer-evaluation','report']
    ap.add_argument('step',choices=steps+['all']);ap.add_argument('--config',type=Path,default=ROOT/'configs/target_speaker_stage3.json')
    args=ap.parse_args();c=load_json(args.config)
    for step in steps if args.step=='all' else [args.step]:
        print('STAGE3',step,flush=True)
        if step.startswith('materialize-'):materialize(c,step.split('-')[1])
        elif step.startswith('infer-'):infer_phase(c,step.split('-')[1])
        else:globals()[step](c)

if __name__=='__main__':main()
