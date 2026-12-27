from __future__ import annotations
import hashlib, json, sys, time
from pathlib import Path
import soundfile as sf
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from deployment.whisper_engine import WhisperEngine
from scripts.evaluate import edit_counts, normalize
LOCAL=ROOT/'results/local/target_speaker_v1'
FOLLOW=LOCAL/'stage5/raw_followup'
OUT=LOCAL/'stage7/whisper_dev_session_explore.json'

def score(ref,hyp):
 a=list(normalize(ref).replace(' ','')); b=list(normalize(hyp).replace(' ',''))
 return edit_counts(a,b)

def main():
 tasks=json.loads((FOLLOW/'tasks_development.json').read_text(encoding='utf8'))
 master=json.loads((LOCAL/'tasks.json').read_text(encoding='utf8'))
 refs={r['source_id']:r['reference'] for r in master if r.get('split')=='development' and r.get('registration')=='same_session' and r.get('kind')=='conversation'}
 qwen=json.loads((FOLLOW/'predictions_development.json').read_text(encoding='utf8'))
 qwen={r['source_id']:r['prediction'] for r in qwen if r.get('method')=='raw_all_03' and r.get('kind')=='conversation' and r.get('registration')=='same_session'}
 routes={r['source_id']:r for r in tasks if r.get('method')=='raw_all_03' and r.get('kind')=='conversation' and r.get('registration')=='same_session'}
 ids=sorted(routes)
 if len(ids)!=48 or set(ids)!=set(refs)&set(ids) or set(ids)!=set(qwen): raise RuntimeError('Dev task/reference inventory mismatch')
 session_names=sorted({routes[s]['session'] for s in ids})
 session_labels={name:chr(65+i) for i,name in enumerate(session_names)}
 report={'split':'Development','purpose':'decoder confirmation and session-consistency screen','task_count':len(ids),'session_count':len(session_names),'transcripts_retained':False,'conditions':[]}
 OUT.parent.mkdir(parents=True,exist_ok=True)
 engine=WhisperEngine(root=ROOT,max_new_tokens=256,num_beams=1,chunk_seconds=19,overlap_seconds=1)
 torch=engine.torch
 for beams in (1,3,5):
  name=f'raw_all_03_beam{beams}_19s'
  engine.num_beams=beams
  torch.cuda.reset_peak_memory_stats()
  by_session={s:{'tasks':0,'reference_units':0,'substitutions':0,'deletions':0,'insertions':0} for s in session_names}
  started=time.perf_counter(); inference=0
  for i,sid in enumerate(ids,1):
   row=routes[sid]; wave,sr=sf.read(ROOT/row['audio'],dtype='float32')
   if sr!=16000 or wave.ndim!=1: raise RuntimeError('Expected mono 16 kHz route audio')
   pred=engine.transcribe_batch([wave],['Chinese'],[''])[0]
   counts=score(refs[sid],pred['text'])
   bucket=by_session[row['session']]
   bucket['tasks']+=1
   for key in ('reference_units','substitutions','deletions','insertions'): bucket[key]+=counts[key]
   inference+=pred['batch_inference_seconds']
   if i%12==0 or i==len(ids): print(f'{name}: {i}/{len(ids)}',flush=True)
  total={'tasks':0,'reference_units':0,'substitutions':0,'deletions':0,'insertions':0}
  sessions=[]
  for session in session_names:
   b=by_session[session]; b['errors']=b['substitutions']+b['deletions']+b['insertions']; b['cer']=b['errors']/b['reference_units']
   for key in total: total[key]+=b[key]
   sessions.append({'session_label':session_labels[session],**b})
  total['errors']=total['substitutions']+total['deletions']+total['insertions']; total['cer']=total['errors']/total['reference_units']
  cond={'name':name,'metrics':total,'sessions':sessions,'inference_seconds_sum':inference,'wall_seconds':time.perf_counter()-started,'cuda_peak_allocated_mib':round(torch.cuda.max_memory_allocated()/1048576,1),'cuda_peak_reserved_mib':round(torch.cuda.max_memory_reserved()/1048576,1)}
  report['conditions'].append(cond)
  temp=OUT.with_suffix('.json.tmp'); temp.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf8'); temp.replace(OUT)
  print(json.dumps(cond,ensure_ascii=False),flush=True)
 print('Saved',OUT,flush=True)
if __name__=='__main__': main()
