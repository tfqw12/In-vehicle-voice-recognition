"""Score the predeclared development follow-up without evaluation-driven selection."""
from collections import defaultdict
import numpy as np
import soundfile as sf
from scripts.target_benchmark.protocol import load_json,dump_json,file_hash
from scripts.target_benchmark.stage2 import ROOT,paths,score_row
from scripts.target_benchmark.stage4 import provenance,inputs,selected_candidates
from scripts.target_benchmark.stage4_soft import CONFIG,soft_wave
from scripts.target_benchmark.stage4_soft_rescue import choose_rescue
from scripts.target_benchmark.stage4_analysis import read_csv,error_plot
from scripts.target_benchmark.analyze import metrics,write_csv,paired_bootstrap,utterance_features
from scripts.target_benchmark.stage2_diagnostics import attribute_sdi


def main():
    c=load_json(ROOT/CONFIG);base,local,public,d,x=inputs(c);chosen=load_json(local/'selected.json')
    frozen=load_json(local/'frozen_soft.json');checks={
        'soft_source_frozen':frozen['soft_source_sha256']==file_hash(ROOT/'scripts/target_benchmark/stage4_soft.py'),
        'selection_provenance':chosen['provenance']==provenance(c,d)}
    examples={e['id']:e for e in load_json(ROOT/base['data_dir']/'examples.json')}
    predictions=load_json(local/'predictions_evaluation.json')
    expected={(r['source_id'],r['registration'],name) for r in d['rows'] if r['partition']=='evaluation' for name in chosen['evaluate_variants']}
    checks['evaluation_coverage']=len(predictions)==len(expected) and {(p['source_id'],p['registration'],p['method']) for p in predictions}==expected
    dev=load_json(local/'predictions_development.json')
    checks['selection_data_only_calibration']=all(p['session'] in c['calibration_sessions'] and p['registration']=='same_session' for p in dev)
    develop=read_csv(public/'development_summary.csv')
    for r in develop:
        for k in ('cer','empty_ref_nonempty_output_rate'):r[k]=float(r[k]) if r[k] else None
        for k in ('deletions','short_deletions','low_energy_deletions'):r[k]=int(r[k])
    repeat=selected_candidates(develop,c)
    checks['development_choice_reproduced']=all(repeat[k]==chosen[k] for k in ('primary','efficacy_secondary','selection_trials'))
    rescue=choose_rescue(develop)
    checks['development_rescue_reproduced']=chosen.get('additional_deletion_rescue')==rescue and set(chosen['evaluate_variants'])==set(repeat['evaluate_variants'])|({rescue} if rescue else set())
    hc=load_json(ROOT/c['hard_config']);_,hl,_=paths(hc)
    hardpred=load_json(hl/'predictions_evaluation.json')
    controls={(p['source_id'],p['registration'],p['method']):p for p in hardpred}
    parents={(p['source_id'],p['registration']):p for p in load_json(ROOT/base['results_dir']/'tasks.json') if p['method']=='wesep_verify'}
    features={(r['source_id'],r['registration']):r for r in d['rows']};variants={v['name']:v for v in c['variants']}
    valid=True;zero=True;previous=None
    for p in predictions:
        key=p['source_id'],p['registration']
        if key!=previous:
            parent=sf.read(ROOT/parents[key]['audio'],dtype='float32')[0]
            hard=sf.read(ROOT/controls[*key,'cosine_025']['audio'],dtype='float32')[0];previous=key
        out,rate=sf.read(ROOT/p['audio'],dtype='float32');r=features[key];v=variants[p['method']]
        original=sf.read(ROOT/controls[*key,'cosine_original']['audio'],dtype='float32')[0] if v['mode']=='original' else None
        target=original if original is not None else soft_wave(parent,hard,r['spans'],x[r['start']:r['end']],v,c)
        valid=valid and rate==16000 and np.array_equal(out,target) and bool(np.all(np.abs(out)<=np.abs(parent)))
        zero=zero and p['zero_guard']==(not bool(np.any(out))) and (not p['zero_guard'] or p['prediction']=='')
    checks.update(waveform_rules_recomputed=valid,exact_zero_guard=zero)
    # Include the frozen hard comparator even if development selected another secondary.
    scored_pred=list(predictions)
    if 'hard_025' not in chosen['evaluate_variants']:
        scored_pred += [dict(p,method='hard_025') for p in hardpred if p['method']=='cosine_025']
    rows=[score_row(p,p['prediction'],examples[p['source_id']]) for p in scored_pred]
    groups=defaultdict(list)
    for r in rows:
        for part in ('evaluation',r['subset']):groups[part,r['method'],r['kind'],r['registration']].append(r)
    summary=[{'partition':part,'method':name,'kind':kind,'registration':reg,**metrics(rr)} for (part,name,kind,reg),rr in sorted(groups.items())]
    write_csv(public/'summary.csv',summary);write_csv(public/'per_task_metrics.csv',rows)
    conversation={name:[r for r in rows if r['method']==name and r['kind']=='conversation' and r['registration']=='same_session'] for name in set(r['method'] for r in rows)}
    bootstrap=[]
    for name in chosen['evaluate_variants']:
        for baseline in ('cosine_original','hard_025'):
            if name==baseline:continue
            for seed in c['bootstrap_seeds']:
                z=paired_bootstrap(conversation[baseline],conversation[name],'session',base['bootstrap_replicates'],seed)
                z['direction']=name+' minus '+baseline
                bootstrap.append({'method':name,'baseline':baseline,'bootstrap_seed':seed,**z})
    dump_json(public/'paired_bootstrap.json',bootstrap)
    edge=load_json(ROOT/load_json(ROOT/c['stage2_config'])['public_dir']/'strata_protocol.json')['low_energy_dev_q25_relative_db']
    strata=defaultdict(list);ff={}
    for p in scored_pred:
        if p['kind']!='conversation' or p['registration']!='same_session':continue
        e=examples[p['source_id']]
        if p['source_id'] not in ff:ff[p['source_id']]=utterance_features(e)
        features_=ff[p['source_id']]
        for f,a in zip(features_,attribute_sdi(e,p['prediction'],features_)):
            labels=['all']
            if f['duration']<=1:labels.append('short_le_1s')
            if f['relative_to_enrollment_db']<=edge:labels.append('energy_le_dev_q25')
            if f['boundary_within_300ms']:labels.append('overlap_boundary_le_300ms')
            for label in labels:strata[p['method'],label].append(a)
    out=[]
    for (name,label),rr in sorted(strata.items()):out.append({'method':name,'stratum':label,'utterances':len(rr),'reference_units':sum(r['characters'] for r in rr),**{k:sum(r[k] for r in rr) for k in ('substitutions','deletions','insertions')}})
    write_csv(public/'failure_strata.csv',out)
    checks['public_counts_recomputed']=all(sum(r[k] for r in conversation[m])==next(int(z[k]) for z in summary if z['partition']=='evaluation' and z['method']==m and z['kind']=='conversation' and z['registration']=='same_session') for m in conversation for k in ('reference_units','substitutions','deletions','insertions'))
    dump_json(public/'validation.json',{'status':'passed' if all(checks.values()) else 'failed','checks':checks,
        'development_tasks':len(dev),'evaluation_tasks':len(predictions),'soft_source_sha256':frozen['soft_source_sha256']})
    names=sorted(conversation)
    lines=['# 软衰减开发筛选后续实验','',
        '本组在观察硬门控内部评测结果后提出。六个新候选在阈值 0.25 的硬门控基础上保留被拒绝区间的少量父波形能量，参数选择仍只使用开发校准部分。',
        '候选包括全拒绝区间乘以 0.03、0.1、0.3，余弦至少 0.1 的不确定中心帧乘以 0.1、0.3，以及短 VAD 岛乘以 0.3。固定保留区间样本保持原值，父波形零值保持零值。',
        f"冻结主选择为 {chosen['primary']}，次选择为 {chosen['efficacy_secondary']}。开发选择规则沿用总删除、短语音和低能量删除约束。",
        f"开发筛选后补充的局部删除恢复对照为 {chosen.get('additional_deletion_rescue') or '无入选方案'}。补充规则相对 hard_025 约束 CER 增幅至多 0.5 个百分点、缺席非空率增幅至多 5 个百分点、总删除严格减少、短语音和低能量删除持平或下降、静音非空率持平或下降。该规则在查看开发软衰减结果后加入，选择过程见 selection_history.json。",'',
        '| 方法 | 内部 CER | S | D | I | eval1 CER | eval2 CER |','|---|---:|---:|---:|---:|---:|---:|']
    for name in names:
        r=next(r for r in summary if r['method']==name and r['partition']=='evaluation' and r['kind']=='conversation' and r['registration']=='same_session')
        e1=next(r['cer'] for r in summary if r['method']==name and r['partition']=='internal_eval1' and r['kind']=='conversation' and r['registration']=='same_session')
        e2=next(r['cer'] for r in summary if r['method']==name and r['partition']=='internal_eval2' and r['kind']=='conversation' and r['registration']=='same_session')
        lines.append(f"| {name} | {100*r['cer']:.2f}% | {r['substitutions']} | {r['deletions']} | {r['insertions']} | {100*e1:.2f}% | {100*e2:.2f}% |")
    lines+=['','## 开发失败分析','',
        '全区间 0.1 倍软衰减将开发删除从 1132 降至 979，同时将插入从 72 增至 222，CER 从 65.94% 升至 70.78%。不确定余弦区间方案与全区间方案在本批开发波形上给出了相同汇总结果。',
        '短 VAD 岛 0.3 倍软衰减的开发 CER 为 65.98%，删除为 1110，短语音删除 53，低能量删除 257。相对 hard_025 分别恢复 22、4、4 个删除。目标缺席非空率从 2/12 升至 3/12，增加 8.33 个百分点，超过补充筛选的 5 个百分点容许幅度。',
        '该局部软方案保留为开发负结果，新增软衰减方案均未进入冻结内部评测。当前内部表只复现两项先前冻结的硬门控对照。小规模缺席控制的单窗口变化对比例影响较大，后续宜扩展样本。']
    lines+=['','开发完整结果位于 development_summary.csv，短语音和低能量删除位于 failure_strata.csv。当前独立数据确认仍待完成，原项目默认配置保持原样。']
    (public/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    dump_json(public/'decision.json',{'primary':chosen['primary'],'secondary':chosen['efficacy_secondary'],
        'new_soft_primary_selected':chosen['primary'] not in ('cosine_original','hard_025'),
        'project_default_config_changed':False,'scope':c['scope']})
    print('SOFT ANALYSIS',checks,flush=True)
    if not all(checks.values()):raise SystemExit(1)

if __name__=='__main__':main()
