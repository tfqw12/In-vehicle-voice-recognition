"""Exploratory cosine-run comparator with the learned probability removed."""
from collections import defaultdict
import hashlib
import shutil
import numpy as np
import soundfile as sf
from scripts.target_benchmark.protocol import load_json,dump_json,mask_audio,file_hash
from scripts.target_benchmark.stage2 import ROOT,paths,score_row,infer as cached_infer
from scripts.target_benchmark.stage3 import inputs,check_frozen,conservative_intervals
from scripts.target_benchmark.analyze import metrics,write_csv,paired_bootstrap


def main():
    c=load_json(ROOT/'configs/target_speaker_stage3.json');base,local,public,d,x,y=inputs(c);check_frozen(c,local,d)
    cc=dict(c,local_dir=c['local_dir']+'/simple_control',public_dir=c['public_dir']+'/simple_control')
    _,sl,sp=paths(cc);audio=sl/'audio';audio.mkdir(exist_ok=True)
    parents={(p['source_id'],p['registration']):p for p in load_json(ROOT/base['results_dir']/'tasks.json') if p['method']=='wesep_verify'}
    tasks=[]
    for r in d['rows']:
        if r['partition']=='fit' or (r['partition']=='calibration' and r['registration']!='same_session'):continue
        parent=parents[(r['source_id'],r['registration'])];wave,rate=sf.read(ROOT/parent['audio'],dtype='float32')
        n=r['end']-r['start'];kept=conservative_intervals(parent['retained_intervals'],r['spans'],np.zeros(n),x[r['start']:r['end']],.3,c)
        out=mask_audio(wave,kept);zero=not bool(np.any(out));same=bool(np.array_equal(out,wave))
        path=ROOT/parent['audio'] if same else audio/(hashlib.sha256(out.astype('<f4').tobytes()).hexdigest()+'.wav')
        if not path.exists():sf.write(path,out,rate,subtype='FLOAT')
        t={k:r[k] for k in ('source_id','session','speaker','split','kind','registration','duration','subset')}
        t.update(id=r['source_id']+'__'+r['registration']+'__cosine_run',method='cosine_run_zero_guard',
            audio=path.relative_to(ROOT).as_posix(),retained_intervals=kept,zero_guard=zero,unchanged=same)
        tasks.append(t)
    dump_json(sl/'all_tasks.json',tasks);dump_json(sl/'tasks.json',[t for t in tasks if not t['zero_guard']])
    # Identical changed waveforms also share the already frozen Stage-3 hypothesis.
    shared=sl/'asr_cache';shared.mkdir(exist_ok=True)
    restored_differences=0
    for path in sorted((local/'asr_cache').glob('*.json')):
        destination=shared/path.name
        if destination.exists():
            restored_differences+=int(load_json(destination)['result']['text']!=load_json(path)['result']['text'])
        shutil.copy2(path,destination)
    dump_json(sp/'shared_waveform_audit.json',{'prior_comparison_output_differences':restored_differences,
        'policy':'Always reuse the earlier frozen main-study result for every byte-identical waveform, independent of transcript quality. Cached results remain immutable during batch replay.'})
    cached_infer(cc)
    found={p['id']:p for p in load_json(sl/'predictions.json')}
    results=[dict(t,prediction='',token_cap_hit=False) if t['zero_guard'] else found[t['id']] for t in tasks]
    dump_json(sl/'all_predictions.json',results)
    examples={e['id']:e for e in load_json(ROOT/base['data_dir']/'examples.json')}
    rows=[score_row(p,p['prediction'],examples[p['source_id']]) for p in results];groups=defaultdict(list)
    for r in rows:
        for part in set((r['split'],r['subset'])):groups[(part,r['kind'],r['registration'])].append(r)
    summary=[{'partition':part,'kind':kind,'registration':reg,'method':'cosine_run_zero_guard',**metrics(rr),
        'registered_speaker_cer':sum(r['registered_errors'] or 0 for r in rr)/sum(r['registered_reference_units'] or 0 for r in rr) if sum(r['registered_reference_units'] or 0 for r in rr) else None} for (part,kind,reg),rr in sorted(groups.items())]
    write_csv(sp/'summary.csv',summary);write_csv(sp/'per_task_metrics.csv',rows)
    candidate=load_json(local/'predictions_evaluation.json');boots=[]
    a=[r for r in rows if r['split']=='evaluation' and r['kind']=='conversation' and r['registration']=='same_session']
    for seed in c['training_seeds']:
        b=[score_row(p,p['prediction'],examples[p['source_id']]) for p in candidate if p['seed']==seed and p['variant']=='combined' and p['kind']=='conversation' and p['registration']=='same_session']
        for bs in c['bootstrap_seeds']:
            z=paired_bootstrap(a,b,'session',base['bootstrap_replicates'],bs);z['direction']='learned router minus cosine-run rule'
            boots.append({'training_seed':seed,'bootstrap_seed':bs,**z})
    dump_json(sp/'learning_comparison.json',boots)
    dump_json(sp/'protocol.json',{'tasks':len(tasks),'method':'Remove the learned probability condition. Keep the same cosine bound, embedding availability, run duration, protected margins and exact-zero guard.',
        'cosine_bound':c['segment_max_cosine'],'run_seconds':c['minimum_negative_run_seconds'],
        'selection':'No tuning. Added after viewing main Stage-3 results as an exploratory attribution comparator.',
        'source_sha256':file_hash(__file__),'training_sha256':file_hash(local/'training.json')})
    print('SIMPLE COSINE CONTROL COMPLETE',len(results),flush=True)

if __name__=='__main__':main()
