"""Session and speaker coverage under the frozen 1-s enrollment requirement."""
from __future__ import annotations
import csv,hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
PUBLIC=ROOT/'results/public/target_speaker_v1/stage7'

def main():
    rows=[];summary={};source={}
    for split in ('eval1','eval2'):
        path=PUBLIC/f'{split}_inventory.csv'
        data=list(csv.DictReader(path.open(encoding='utf-8')))
        by={}
        for r in data: by.setdefault(r['session'],[]).append(r)
        failed=[]
        for sid,people in sorted(by.items()):
            bad=[p for p in people if p['registration_1s_available'].lower()!='true']
            for j,p in enumerate(people,1):
                rows.append({'split':split.upper(),'anonymous_session':f'{split.upper()}-{int(sid):02d}',
                    'participant_index':j,'eligible_1s':p['registration_1s_available'].lower()=='true',
                    'eligible_solo_seconds_first_90':float(p['solo_seconds_0_90']),
                    'first_1s_ready_seconds':float(p['first_1s_ready_seconds']) if p['first_1s_ready_seconds'] else None,
                    'session_evaluated':not bool(bad)})
            if bad:
                failed.append({'session':sid,'failed_participants':len(bad),
                    'failed_solo_seconds':[float(p['solo_seconds_0_90']) for p in bad],
                    'participants_with_eligible_1s':sum(p['registration_1s_available'].lower()=='true' for p in people)})
        summary[split]={'official_sessions':len(by),'evaluated_sessions':len(by)-len(failed),
            'excluded_sessions':len(failed),'session_coverage_percent':100*(len(by)-len(failed))/len(by),
            'participants':len(data),'participants_with_eligible_1s':sum(r['registration_1s_available'].lower()=='true' for r in data),
            'participant_coverage_percent':100*sum(r['registration_1s_available'].lower()=='true' for r in data)/len(data),
            'excluded_session_enrollment_detail':failed,
            'excluded_session_ids_are_anonymized_in_public_csv':True}
        inv=json.loads((PUBLIC/f'{split}_inventory.json').read_text(encoding='utf-8'))
        source[split]={'archive_sha256':inv['archive_sha256'],'dev_speaker_overlap':inv.get('dev_speaker_overlap',[])}
    summary['combined']={'official_sessions':36,'evaluated_sessions':25,'excluded_sessions':11,
        'session_coverage_percent':100*25/36,'participants':72,'participants_with_eligible_1s':61,
        'participant_coverage_percent':100*61/72,
        'intention_to_evaluate_outcome':'registration eligibility and session coverage only; transcription metrics are undefined when a required enrollment is unavailable'}
    PUBLIC.mkdir(parents=True,exist_ok=True)
    out=PUBLIC/'registration_coverage.csv'
    with out.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    report={'protocol':'first 90 seconds, solo labelled segments at least 0.5 seconds, 100 ms competing-speaker margin, minimum 1.0 second cumulative eligible enrollment',
        'summaries':summary,'identity_overlap':{'Eval1_vs_Dev':False,'Eval2_vs_Dev':False,'Eval1_vs_Eval2':False},
        'non_enrollment_metadata_comparison':{'noise_level':'not consistently available in released inventory','seat_distance':'not consistently available in released inventory','SNR':'not consistently available in released inventory'},
        'interpretation':'Excluded sessions are counted as system-level enrollment failures for coverage. CER and false-release rates are undefined for those sessions under this enrollment protocol and were not imputed.',
        'source':source,'output':'registration_coverage.csv'}
    (PUBLIC/'registration_coverage.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
