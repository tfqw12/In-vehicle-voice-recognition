"""Separate stratum score changes with and without local waveform recovery."""
from collections import defaultdict
import numpy as np
import soundfile as sf
from scripts.target_benchmark.protocol import ROOT,load_json,dump_json
from scripts.target_benchmark.stage2 import paths
from scripts.target_benchmark.stage5_raw import config as raw_config
from scripts.target_benchmark.stage5_low_vad import config as low_config
from scripts.target_benchmark.analyze import utterance_features,write_csv
from scripts.target_benchmark.stage2_diagnostics import attribute_sdi


def analyze(c):
    base,local,public=paths(c);ss=load_json(local/'selected.json');name=ss['rescue']
    if not name:return
    ex={e['id']:e for e in load_json(ROOT/base['data_dir']/'examples.json')}
    edge=load_json(ROOT/load_json(ROOT/c['stage2_config'])['public_dir']/'strata_protocol.json')['low_energy_dev_q25_relative_db']
    rows=[];groups=defaultdict(list)
    for phase in ('development','evaluation'):
        path=local/('predictions_'+phase+'.json')
        if not path.exists():continue
        pp=load_json(path);hard={(p['source_id'],p['registration']):p for p in pp if p['method']=='hard_025'}
        for p in pp:
            if p['method']!=name or p['kind']!='conversation' or p['registration']!='same_session':continue
            e=ex[p['source_id']];hp=hard[e['id'],'same_session'];hw=sf.read(ROOT/hp['audio'],dtype='float32')[0];out=sf.read(ROOT/p['audio'],dtype='float32')[0]
            ff=utterance_features(e);aa=attribute_sdi(e,p['prediction'],ff);bb=attribute_sdi(e,hp['prediction'],ff)
            for f,a,b in zip(ff,aa,bb):
                lo,hi=round(f['start']*16000),round(f['end']*16000);restored=int(np.sum((hw[lo:hi]==0)&(out[lo:hi]!=0)))
                r=dict(phase=phase,method=name,source_id=e['id'],utterance_id=f['utterance_id'],reference_units=f['characters'],restored_samples=restored,
                    waveform_changed=not bool(np.array_equal(hw[lo:hi],out[lo:hi])),delta_deletions=a['deletions']-b['deletions'],delta_substitutions=a['substitutions']-b['substitutions'],
                    delta_s_plus_d=a['deletions']+a['substitutions']-b['deletions']-b['substitutions'],
                    baseline_zero=not bool(np.any(hw[lo:hi])),output_zero=not bool(np.any(out[lo:hi])))
                rows.append(r)
                labels=['all']+(['short_le_1s'] if f['duration']<=1 else [])+(['low_energy'] if f['relative_to_enrollment_db']<=edge else [])
                for label in labels:groups[phase,label,'local_waveform_recovered' if restored else 'local_waveform_unchanged'].append(r)
    summary=[]
    for (phase,label,cohort),rr in sorted(groups.items()):
        summary.append(dict(phase=phase,method=name,stratum=label,cohort=cohort,utterances=len(rr),reference_units=sum(r['reference_units'] for r in rr),
            delta_deletions=sum(r['delta_deletions'] for r in rr),delta_substitutions=sum(r['delta_substitutions'] for r in rr),delta_s_plus_d=sum(r['delta_s_plus_d'] for r in rr),
            restored_seconds=sum(r['restored_samples'] for r in rr)/16000,zero_utterances_recovered=sum(r['baseline_zero'] and not r['output_zero'] for r in rr)))
    write_csv(public/'stratum_recovery_audit.csv',summary);write_csv(public/'utterance_recovery_audit.csv',rows)
    dump_json(public/'recovery_audit_protocol.json',dict(comparator='hard_025',waveform_test='Exact samples within annotated target utterance interval.',
        interpretation='A full-window ASR text can change in a locally unchanged interval when other audio changes. Edit-alignment shifts can also move S and D between utterances. Recovery cohorts separate these effects from local nonzero-sample restoration.'))
    print('STRATUM RECOVERY AUDIT',c['version'],len(rows),flush=True)


def main():
    for c in (raw_config(),low_config()):
        if (ROOT/c['local_dir']/'selected.json').exists():analyze(c)

if __name__=='__main__':main()
