"""Post-hoc observable guards on the frozen segment router hypotheses."""
from collections import defaultdict
from pathlib import Path
import numpy as np
import soundfile as sf
from scripts.target_benchmark.protocol import load_json,dump_json,file_hash
from scripts.target_benchmark.stage2 import ROOT,paths,score_row
from scripts.target_benchmark.analyze import metrics,paired_bootstrap,write_csv


def run(config):
    base,local,public=paths(config)
    examples={e['id']:e for e in load_json(ROOT/base['data_dir']/'examples.json')}
    rows=load_json(local/'predictions.json')
    route={(r['source_id'],r['registration']):r for r in load_json(local/'route_info.json')}
    scored=[]
    for p in rows:
        if p['method']!='segment_router':continue
        waveform=sf.read(ROOT/p['audio'],dtype='float32')[0]
        nonzero=bool(np.any(waveform!=0))
        window=route[(p['source_id'],p['registration'])]['window_accept']
        for name,accept in [('router_with_zero_guard',nonzero),('router_with_window_gate',window),
                            ('router_with_both_guards',window and nonzero)]:
            text=p['prediction'] if accept else ''
            scored.append(score_row({**p,'method':name},text,examples[p['source_id']]))
    groups=defaultdict(list)
    for r in scored:
        for part in set((r['split'],r['subset'])):groups[(part,r['kind'],r['registration'],r['method'])].append(r)
    summary=[{'partition':part,'kind':kind,'registration':reg,'method':method,**metrics(v)}
        for (part,kind,reg,method),v in sorted(groups.items())]
    write_csv(public/'combined_route_per_task.csv',scored);write_csv(public/'combined_route_summary.csv',summary)
    baseline=[score_row(p,p['prediction'],examples[p['source_id']])
        for p in load_json(ROOT/base['results_dir']/'predictions.json')
        if p['method']=='wesep_verify' and p['registration']=='same_session' and p['kind']=='conversation' and p['split']=='evaluation']
    ci=[]
    for method in ('router_with_zero_guard','router_with_window_gate','router_with_both_guards'):
        other=groups[('evaluation','conversation','same_session',method)]
        for seed in config['bootstrap_seeds']:
            ci.append({'method':method,'seed':seed,**paired_bootstrap(baseline,other,'session',2000,seed),
                'direction':'candidate minus wesep_verify, negative favors candidate'})
    dump_json(public/'combined_route_bootstrap.json',ci)
    dump_json(public/'combined_route_protocol.json',{'status':'Exploratory post-hoc diagnostic after inspecting all-zero ASR hallucinations.',
        'zero_guard':'Skip ASR and emit empty text exactly when every waveform sample is zero.',
        'window_guard':'Reuse the frozen calibrated-window acceptance. No parameter refitting.',
        'output_policy':'Accepted signals use the identical cached router hypothesis. Rejected signals emit empty text.',
        'source_sha256':file_hash(Path(__file__))})
    lines=['# Exploratory combinations of observable guards','',
        'These post-hoc diagnostic combinations reuse frozen models and hypotheses. The zero guard detects an exactly zero waveform. The window guard reuses the previously frozen classifier.',
        '', '| Method | Conversation CER | Target-absent nonempty | Silence nonempty |','|---|---:|---:|---:|']
    for method in ('router_with_zero_guard','router_with_window_gate','router_with_both_guards'):
        def get(kind):return next(r for r in summary if r['partition']=='evaluation' and r['kind']==kind and r['registration']=='same_session' and r['method']==method)
        a,b,c=get('conversation'),get('target_absent'),get('synthetic_silence')
        lines.append(f"| {method} | {100*a['cer']:.2f}% | {100*b['empty_ref_nonempty_output_rate']:.2f}% | {100*c['empty_ref_nonempty_output_rate']:.2f}% |")
    (public/'combined_routes.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    print('COMBINED GUARD DIAGNOSTIC COMPLETE')

if __name__=='__main__':run(load_json(ROOT/'configs/target_speaker_stage2.json'))
