"""Run and score target-VAD time-extension ablations using cached benchmark tasks."""
from __future__ import annotations
import argparse, csv, json, sys, time
from pathlib import Path
import numpy as np
import soundfile as sf
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.evaluate import normalize, edit_counts
from scripts.target_benchmark.protocol import dump_json, load_json, mask_audio, merge_intervals, relative


def write_csv(path,rows):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    fields=[]
    for r in rows:
        for k in r:
            if k not in fields: fields.append(k)
    with path.open('w',encoding='utf-8',newline='') as h:
        w=csv.DictWriter(h,fieldnames=fields);w.writeheader();w.writerows(rows)

def expand(intervals, amount, duration):
    return merge_intervals([[max(0,a-amount),min(duration,b+amount)] for a,b in intervals])

def subset(speaker,split):
    if split=='development': return 'development'
    return 'eval1' if speaker in ('P0181','P0182') else 'eval2'

def score(reference,hypothesis):
    return edit_counts(list(normalize(reference).replace(' ','')),list(normalize(hypothesis).replace(' ','')))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',type=Path,default=ROOT/'configs/target_speaker_v1.json');ap.add_argument('--batch-size',type=int,default=4);ap.add_argument('--device',default='cuda');args=ap.parse_args()
    config=load_json(args.config); local=ROOT/config['results_dir']; public=ROOT/config['public_dir']; data=ROOT/config['data_dir']
    examples={x['id']:x for x in load_json(data/'examples.json')}; tasks=load_json(local/'tasks.json'); preds=load_json(local/'predictions.json')
    target_tasks=[x for x in tasks if x['method']=='target_vad' and x['registration']=='same_session' and x['kind']=='conversation']
    pred_by={x['id']:x for x in preds}; base_by={x['source_id']:x for x in target_tasks}
    root=local/'stage1_extension'; audio_dir=root/'audio'; audio_dir.mkdir(parents=True,exist_ok=True)
    variants=[]
    for ms in (0,100,200,300):
        amount=ms/1000
        for task in target_tasks:
            ex=examples[task['source_id']]
            if ms==0:
                audio=ROOT/task['audio']
                intervals=task['retained_intervals']
            else:
                source,_=sf.read(ROOT/ex['audio'],dtype='float32')
                intervals=expand(task['retained_intervals'],amount,float(task['duration']))
                audio=audio_dir/f"{task['source_id']}_{ms}ms.wav"
                if not audio.exists(): sf.write(audio,mask_audio(source,intervals),16000,subtype='FLOAT')
            variants.append({'id':f"{task['source_id']}__target_vad_ext_{ms}ms",'source_id':task['source_id'],'extension_ms':ms,'audio':relative(audio),
                             'reference':task['reference'],'split':task['split'],'session':task['session'],'speaker':task['speaker'],'duration':task['duration'],
                             'retained_intervals':intervals})
    dump_json(root/'tasks.json',variants)
    predictions={}
    pending=[]
    partial_path=root/'predictions_partial.json'
    partial_by={x['id']:x for x in load_json(partial_path)} if partial_path.exists() else {}
    for row in variants:
        if row['extension_ms']==0:
            predictions[row['id']]={'id':row['id'],'text':pred_by[base_by[row['source_id']]['id']]['prediction'],'source':'cached target_vad'}
        else:
            if row['id'] in partial_by: predictions[row['id']]=partial_by[row['id']]
            else: pending.append(row)
    if pending:
        import torch
        from deployment.asr_engine import ASREngine
        torch.set_num_threads(4)
        engine=ASREngine(root=ROOT,attention=config['asr']['attention'],max_new_tokens=config['asr']['max_new_tokens'],chunk_mode=config['asr']['chunk_mode'],chunk_seconds=config['asr']['chunk_seconds'],chunk_overlap_seconds=config['asr']['chunk_overlap_seconds'])
        # warm-up
        warm,_=sf.read(ROOT/pending[0]['audio'],dtype='float32');engine.transcribe_batch([warm],['Chinese'],[''])
        for offset in range(0,len(pending),args.batch_size):
            group=pending[offset:offset+args.batch_size]; waves=[]
            for row in group:
                wave,_=sf.read(ROOT/row['audio'],dtype='float32');waves.append(wave)
            out=engine.transcribe_batch(waves,['Chinese']*len(group),['']*len(group))
            for row,result in zip(group,out): predictions[row['id']]={'id':row['id'],'text':result['text'],'source':'fresh ASR'}
            dump_json(root/'predictions_partial.json',list(predictions.values()))
            print('EXTENSION ASR',min(offset+len(group),len(pending)),'/',len(pending),flush=True)
    dump_json(root/'predictions.json',list(predictions.values()))
    rows=[]
    for row in variants:
        c=score(row['reference'],predictions[row['id']]['text']); ex=examples[row['source_id']]
        target_seconds=sum(b-a for a,b in [(x['start'],x['end']) for x in ex['intervals'] if x['speaker']==ex['target_speaker']])
        retained=sum(b-a for a,b in row['retained_intervals'])
        rows.append({'source_id':row['source_id'],'extension_ms':row['extension_ms'],'split':row['split'],'eval_subset':subset(row['speaker'],row['split']),
                     'session':row['session'],'speaker':row['speaker'],'duration':row['duration'],'retained_seconds':retained,
                     'target_label_seconds':target_seconds,'retained_fraction':retained/max(float(row['duration']),1e-12),
                     'errors':c['errors'],'substitutions':c['substitutions'],'deletions':c['deletions'],'insertions':c['insertions'],'reference_units':c['reference_units'],
                     'cer':c['errors']/c['reference_units'] if c['reference_units'] else None})
    write_csv(public/'stage1_time_extension_per_task.csv',rows)
    summary=[]
    for subset_name,ext in sorted({(r['eval_subset'],r['extension_ms']) for r in rows}):
        cur=[r for r in rows if r['eval_subset']==subset_name and r['extension_ms']==ext]
        refs=sum(r['reference_units'] for r in cur);errs=sum(r['errors'] for r in cur)
        summary.append({'eval_subset':subset_name,'extension_ms':ext,'n':len(cur),'reference_units':refs,'errors':errs,'substitutions':sum(r['substitutions'] for r in cur),'deletions':sum(r['deletions'] for r in cur),'insertions':sum(r['insertions'] for r in cur),'cer':errs/refs if refs else None,'mean_retained_fraction':float(np.mean([r['retained_fraction'] for r in cur]))})
    write_csv(public/'stage1_time_extension_summary.csv',summary)
    report={'scope':'same-session conversation windows, target_vad mask with symmetric boundary expansion','extensions_ms':[0,100,200,300],'rows':len(rows),'fresh_gpu_inference_rows':len(pending),'zero_ms_source':'cached target_vad predictions','summary':summary,'known_limitations':['Expansion is applied to the target-VAD retained mask before ASR. It may admit neighboring competitor speech near annotation boundaries.','This ablation covers same-session conversation windows. Registration stress conditions remain in the existing benchmark.']}
    dump_json(public/'stage1_time_extension_report.json',report)
    (public/'stage1_time_extension_report.md').write_text('# Stage-1 time-extension ablation\n\n'+json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('TIME EXTENSION COMPLETE',len(rows),flush=True)
if __name__=='__main__':main()
