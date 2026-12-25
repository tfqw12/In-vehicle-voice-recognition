"""Development-only VAD and local-identity coverage for target speech strata."""
from collections import defaultdict
from scripts.target_benchmark.protocol import ROOT,load_json,intersection_seconds,merge_intervals,dump_json
from scripts.target_benchmark.stage2 import paths
from scripts.target_benchmark.stage5_raw import config as raw_config,raw_intervals
from scripts.target_benchmark.stage5_low_vad import config as low_config
from scripts.target_benchmark.analyze import utterance_features,write_csv


def main():
    rc=raw_config();lc=low_config();base,rl,rp=paths(rc);_,ll,lp=paths(lc)
    ex={e['id']:e for e in load_json(ROOT/base['data_dir']/'examples.json')}
    edge=load_json(ROOT/load_json(ROOT/rc['stage2_config'])['public_dir']/'strata_protocol.json')['low_energy_dev_q25_relative_db']
    records=[];groups=defaultdict(list)
    for path in sorted((ll/'island_features').glob('*.json')):
        sid=path.name.split('__')[0];e=ex[sid]
        if e['session'] not in lc['calibration_sessions']:continue
        default=load_json(rl/'island_features'/path.name)['islands'];low=load_json(path)['islands']
        for threshold in (.5,.25,.15):
            islands=default if threshold==.5 else [s for s in low if s['vad_threshold']==threshold]
            vad=merge_intervals([[s['start'],s['end']] for s in islands])
            approved=raw_intervals(islands,dict(scope='all',threshold=.3,missing_only=False),rc)
            for f in utterance_features(e):
                coverage=intersection_seconds(vad,f['start'],f['end'])/f['duration'];identity=intersection_seconds(approved,f['start'],f['end'])/f['duration']
                r=dict(source_id=sid,utterance_id=f['utterance_id'],vad_threshold=threshold,vad_coverage=coverage,identity_coverage=identity,
                    short_le_1s=f['duration']<=1,low_energy=f['relative_to_enrollment_db']<=edge)
                records.append(r)
                for label in ['all']+(['short_le_1s'] if r['short_le_1s'] else [])+(['low_energy'] if r['low_energy'] else []):groups[threshold,label].append(r)
    rows=[]
    for (threshold,label),rr in sorted(groups.items()):
        rows.append(dict(vad_threshold=threshold,stratum=label,utterances=len(rr),vad_coverage_le_10pct=sum(r['vad_coverage']<=.1 for r in rr),identity_coverage_le_10pct=sum(r['identity_coverage']<=.1 for r in rr),mean_vad_coverage=sum(r['vad_coverage'] for r in rr)/len(rr),mean_identity_coverage=sum(r['identity_coverage'] for r in rr)/len(rr)))
    write_csv(lp/'vad_coverage.csv',rows);write_csv(lp/'utterance_vad_coverage.csv',records)
    dump_json(lp/'vad_coverage_protocol.json',dict(scope='Development calibration, same-session enrollment only.',identity_cosine=.3,
        settings='Default .5 uses 150ms minimum speech and 150ms minimum silence. Lower thresholds use 80ms and 100ms. Padding remains 80ms.',interpretation='Joint VAD proposal sensitivity. Overlapping target and competitor speech can contribute to coverage.'))
    print('VAD COVERAGE',rows,flush=True)

if __name__=='__main__':main()
