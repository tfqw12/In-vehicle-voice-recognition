"""Text-free failure attribution for local-island and bounded-support rescue."""
from __future__ import annotations
import argparse
from collections import defaultdict
import numpy as np
import soundfile as sf
from scripts.target_benchmark.protocol import ROOT,load_json,dump_json,intersection_seconds,merge_intervals
from scripts.target_benchmark.stage2 import paths,score_row
from scripts.target_benchmark.stage5 import CONFIG
from scripts.target_benchmark.analyze import metrics,utterance_features,write_csv,paired_bootstrap
from scripts.target_benchmark.stage2_diagnostics import attribute_sdi
from scripts.target_benchmark.stage1_analysis import mask_indices


def analyze(c):
    israw=c['version'].startswith(('stage5_raw_','stage5_low_vad_'))
    base,local,public=paths(c);ex={e['id']:e for e in load_json(ROOT/base['data_dir']/'examples.json')}
    c2=load_json(ROOT/c['stage2_config']);edge=load_json(ROOT/c2['public_dir']/'strata_protocol.json')['low_energy_dev_q25_relative_db']
    scored=[];utterances=[];strata=defaultdict(list);acoustic=[];changed=[];ff={}
    for phase in ('development','evaluation'):
        if not (local/('predictions_'+phase+'.json')).exists():continue
        pp=load_json(local/('predictions_'+phase+'.json'));hard={(p['source_id'],p['registration']):p for p in pp if p['method']=='hard_025'}
        for p in pp:
            s=score_row(p,p['prediction'],ex[p['source_id']]);s['phase']=phase;scored.append(s)
            if p['kind']!='conversation' or p['registration']!='same_session':continue
            e=ex[p['source_id']]
            if e['id'] not in ff:ff[e['id']]=utterance_features(e)
            f=ff[e['id']];at=attribute_sdi(e,p['prediction'],f)
            out=sf.read(ROOT/p['audio'],dtype='float32')[0]
            parent=sf.read(ROOT/base['results_dir']/'extracted'/f"{e['id']}_same_session.wav",dtype='float32')[0]
            ref=sf.read(ROOT/hard[e['id'],'same_session']['audio'],dtype='float32')[0]
            tm=mask_indices(len(out),16000,[(z['start'],z['end']) for z in e['intervals'] if z['speaker']==e['target_speaker']])
            cm=mask_indices(len(out),16000,[(z['start'],z['end']) for z in e['intervals'] if z['speaker']!=e['target_speaker']])
            restored=(ref==0)&(out!=0);removed=(ref!=0)&(out==0)
            if p['method'] not in ('hard_025','cosine_original'):
                for label,active in [('target_only',tm&~cm),('competitor_only',cm&~tm),('overlap',tm&cm),('neither',~(tm|cm))]:
                    changed.append(dict(phase=phase,method=p['method'],source_id=e['id'],activity=label,
                        restored_seconds=int(np.sum(restored&active))/16000,suppressed_seconds=int(np.sum(removed&active))/16000))
            for label,active in [('target_only',tm&~cm),('competitor_only',cm&~tm)]:
                den=float(np.sum(parent[active].astype('float64')**2));num=float(np.sum(out[active].astype('float64')**2))
                acoustic.append(dict(phase=phase,method=p['method'],source_id=e['id'],activity=label,
                    extraction_energy=den,output_energy=num,retention=num/den if den>1e-12 else None))
            for u,a in zip(f,at):
                lo,hi=round(u['start']*16000),round(u['end']*16000)
                den=float(np.sum(parent[lo:hi].astype('float64')**2));num=float(np.sum(out[lo:hi].astype('float64')**2))
                z=dict(phase=phase,method=p['method'],source_id=e['id'],session=p['session'],utterance_id=u['utterance_id'],
                    reference_units=u['characters'],duration=u['duration'],relative_to_enrollment_db=u['relative_to_enrollment_db'],
                    short_le_1s=u['duration']<=1,energy_le_dev_q25=u['relative_to_enrollment_db']<=edge,
                    overlap_boundary_le_300ms=u['boundary_within_300ms'],retention=num/den if den>1e-12 else None,
                    output_zero=not bool(np.any(out[lo:hi])),**{k:a[k] for k in ('substitutions','deletions','insertions')})
                utterances.append(z)
                labels=['all']+[key for key in ('short_le_1s','energy_le_dev_q25','overlap_boundary_le_300ms') if z[key]]
                for label in labels:strata[phase,p['method'],label].append(z)
    from scripts.target_benchmark.stage1_analysis import source_sir,sir_bin,overlap_bin
    sir_edges=load_json(ROOT/c2['public_dir']/'strata_protocol.json')['sir_dev_p10_p50_p90_db']
    acoustic_strata=defaultdict(list);source_cache={}
    for r in scored:
        if r['phase']!='evaluation' or r['kind']!='conversation' or r['registration']!='same_session':continue
        sid=r['source_id']
        if sid not in source_cache:
            e=ex[sid];target=merge_intervals([(z['start'],z['end']) for z in e['intervals'] if z['speaker']==e['target_speaker']]);comp=merge_intervals([(z['start'],z['end']) for z in e['intervals'] if z['speaker']!=e['target_speaker']])
            wave=sf.read(ROOT/e['audio'],dtype='float32')[0];sir=source_sir(wave,target,comp)
            overlap=sum(intersection_seconds(comp,a,b) for a,b in target)/max(sum(b-a for a,b in target),1e-9)
            source_cache[sid]=dict(sir=sir_bin(sir,sir_edges),overlap=overlap_bin(overlap))
        for dimension,label in source_cache[sid].items():acoustic_strata[r['method'],dimension,label].append(r)
    write_csv(public/'acoustic_strata.csv',[dict(method=name,dimension=dimension,stratum=label,**metrics(rr)) for (name,dimension,label),rr in sorted(acoustic_strata.items())])
    groups=defaultdict(list)
    for r in scored:
        for part in dict.fromkeys((r['phase'],r['subset'])):groups[part,r['method'],r['kind'],r['registration']].append(r)
    summary=[]
    for (part,name,kind,reg),rr in sorted(groups.items()):
        registered=sum(r['registered_reference_units'] or 0 for r in rr)
        summary.append(dict(partition=part,method=name,kind=kind,registration=reg,**metrics(rr),registered_speaker_cer=sum(r['registered_errors'] or 0 for r in rr)/registered if registered else None))
    ss=[]
    for (phase,method,label),rr in sorted(strata.items()):
        den=sum(r['reference_units'] for r in rr);valid=[r['retention'] for r in rr if r['retention'] is not None]
        ss.append(dict(phase=phase,method=method,stratum=label,utterances=len(rr),reference_units=den,
            **{k:sum(r[k] for r in rr) for k in ('substitutions','deletions','insertions')},
            deletion_rate=sum(r['deletions'] for r in rr)/den if den else None,mean_retention=float(np.mean(valid)) if valid else None,
            output_zero_utterances=sum(r['output_zero'] for r in rr)))
    if (local/'predictions_evaluation.json').exists():
        from scripts.target_benchmark.stage4_analysis import error_plot
        error_plot(public,summary,load_json(local/'selected.json')['evaluate_variants'])
    write_csv(public/'summary.csv',summary);write_csv(public/'failure_strata.csv',ss);write_csv(public/'utterance_metrics.csv',utterances)
    write_csv(public/'per_task_metrics.csv',scored);write_csv(public/'changed_activity.csv',changed);write_csv(public/('relative_extraction_energy.csv' if israw else 'same_gain_retention.csv'),acoustic)
    bootstrap=[]
    selected=load_json(local/'selected.json')
    if selected['rescue'] and (local/'predictions_evaluation.json').exists():
        by={n:[r for r in scored if r['phase']=='evaluation' and r['method']==n and r['kind']=='conversation' and r['registration']=='same_session'] for n in selected['evaluate_variants']}
        for control in ('hard_025','cosine_original'):
            for seed in c['bootstrap_seeds']:
                bootstrap.append(dict(method=selected['rescue'],baseline=control,seed=seed,**dict(paired_bootstrap(by[control],by[selected['rescue']],'session',base['bootstrap_replicates'],seed),direction=selected['rescue']+' minus '+control)))
    dump_json(public/'paired_bootstrap.json',bootstrap)
    deletion_boot=[]
    if selected['rescue'] and (local/'predictions_evaluation.json').exists():
        for control in ('hard_025','cosine_original'):
            for label in ('all','short_le_1s','energy_le_dev_q25','overlap_boundary_le_300ms'):
                by={}
                for name in (control,selected['rescue']):
                    groups_u=defaultdict(lambda:dict(reference_units=0,errors=0))
                    for u in utterances:
                        if u['phase']!='evaluation' or u['method']!=name or (label!='all' and not u[label]):continue
                        z=groups_u[u['source_id']];z.update(source_id=u['source_id'],session=u['session']);z['reference_units']+=u['reference_units'];z['errors']+=u['deletions']
                    by[name]=list(groups_u.values())
                for seed in c['bootstrap_seeds']:
                    deletion_boot.append(dict(method=selected['rescue'],baseline=control,stratum=label,seed=seed,
                        **dict(paired_bootstrap(by[control],by[selected['rescue']],'session',base['bootstrap_replicates'],seed),
                        direction=selected['rescue']+' minus '+control),metric='D/reference difference'))
    dump_json(public/'deletion_bootstrap.json',deletion_boot)
    sd_boot=[]
    if selected['rescue'] and (local/'predictions_evaluation.json').exists():
        for control in ('hard_025','cosine_original'):
            for label in ('all','short_le_1s','energy_le_dev_q25','overlap_boundary_le_300ms'):
                by={}
                for name in (control,selected['rescue']):
                    gg=defaultdict(lambda:dict(reference_units=0,errors=0))
                    for u in utterances:
                        if u['phase']!='evaluation' or u['method']!=name or (label!='all' and not u[label]):continue
                        z=gg[u['source_id']];z.update(source_id=u['source_id'],session=u['session']);z['reference_units']+=u['reference_units'];z['errors']+=u['deletions']+u['substitutions']
                    by[name]=list(gg.values())
                for seed in c['bootstrap_seeds']:
                    r=paired_bootstrap(by[control],by[selected['rescue']],'session',base['bootstrap_replicates'],seed);r['direction']=selected['rescue']+' minus '+control
                    sd_boot.append(dict(method=selected['rescue'],baseline=control,stratum=label,seed=seed,**r,metric='(S+D)/reference difference'))
    dump_json(public/'stratum_s_plus_d_bootstrap.json',sd_boot)
    resources=[]
    for path in sorted(local.glob('asr_run_*.json')):
        r=load_json(path)
        resources.append({k:r[k] for k in ('gpu','fresh_unique_inputs','model_load_seconds','run_wall_seconds','peak_allocated_mb','peak_reserved_mb')})
    dump_json(public/'quality_resources.json',dict(runs=resources,total_fresh_unique_inputs=sum(r['fresh_unique_inputs'] for r in resources),scope='Feature preparation, batch-four ASR quality inference and fresh end-to-end timing are separate measurements.'))
    dump_json(public/'analysis_protocol.json',dict(low_energy_dev_q25_relative_db=edge,
        attribution='Text alignment assigns S/D/I to annotated utterances. No ASR word-time alignment. Empty-reference errors remain in full-window metrics.',
        gain=('Raw fallback is globally peak-matched. Energy relative to extraction compares different waveforms, may exceed one, and includes residual crosstalk.' if israw else 'Output and saved unverified extraction share gain. Retention on target-only intervals is a waveform-preservation diagnostic including residual crosstalk.'),
        sir='Mixture target-only versus competitor-only energy proxy using frozen dev edges. Delay and mixture-channel calibrated overlap SIR remains separate.',
        sample_activity='Restored seconds accumulate across target tasks, including different target identities on shared recordings.',
        scope=c['scope'],selection=selected['rescue']))
    lines=['# 局部声纹与有限恢复实验','','## 开发校准结果','',
        '所有候选仅使用音频与注册录音构造决策。短语音和低能量参考分层仅用于开发选择及事后诊断。低能量界值沿用开发集冻结结果。','',
        '| 方法 | CER | S | D | I | 短语音 D | 低能量 D | 短语音 S+D | 低能量 S+D | 目标缺席非空 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    dev=load_json(local/'predictions_development.json')
    for v in c['variants']:
        n=v['name'];r=next(z for z in summary if z['partition']=='development' and z['method']==n and z['kind']=='conversation' and z['registration']=='same_session')
        short=next(z['deletions'] for z in ss if z['phase']=='development' and z['method']==n and z['stratum']=='short_le_1s')
        low=next(z['deletions'] for z in ss if z['phase']=='development' and z['method']==n and z['stratum']=='energy_le_dev_q25')
        absent=next(z['empty_ref_nonempty_output_rate'] for z in summary if z['partition']=='development' and z['method']==n and z['kind']=='target_absent' and z['registration']=='same_session')
        short_sd=next(z['deletions']+z['substitutions'] for z in ss if z['phase']=='development' and z['method']==n and z['stratum']=='short_le_1s')
        low_sd=next(z['deletions']+z['substitutions'] for z in ss if z['phase']=='development' and z['method']==n and z['stratum']=='energy_le_dev_q25')
        lines.append(f"| {n} | {r['cer']:.2%} | {r['substitutions']} | {r['deletions']} | {r['insertions']} | {short} | {low} | {short_sd} | {low_sd} | {absent:.2%} |")
    lines+=['','## 选择与证据范围','',f"开发选择结果为 `{selected['rescue']}`。候选须降低总删除，并改善短语音或低能量删除，同时满足 CER、目标缺席和静音约束。",
        '当前评测集沿用此前已反复查看的 AISHELL-5 Dev 内部身份划分。本轮属于适应性内部验证，后续投稿需要补充独立确认。',
        '规则与默认参数保持分离。目标缺席与注册失配结果同时保留。高置信筛选与后续扩展的选择历史分别留档。',
        '','## 失败分析文件','',
        '- `failure_strata.csv` 汇总短语音、低能量与重叠边界的删除及波形保留。',
        '- `changed_activity.csv` 区分恢复样本落在目标独讲、竞争者独讲、重叠和双方无标注区域的累计秒数。',
        '- `utterance_metrics.csv` 保存无文本的逐话语错误与能量保留。',
        ('- `relative_extraction_energy.csv` 报告原始混合音频回退与提取波形的能量比，允许大于一。' if israw else '- `same_gain_retention.csv` 使用同增益的完整提取波形作为参照。'),'']
    if (local/'predictions_evaluation.json').exists():
        lines+=['','## 冻结参数后的适应性内部验证','','| 方法 | CER | S | D | I | 目标缺席非空 |','|---|---:|---:|---:|---:|---:|']
        for n in selected['evaluate_variants']:
            r=next(z for z in summary if z['partition']=='evaluation' and z['method']==n and z['kind']=='conversation' and z['registration']=='same_session')
            absent=next(z['empty_ref_nonempty_output_rate'] for z in summary if z['partition']=='evaluation' and z['method']==n and z['kind']=='target_absent' and z['registration']=='same_session')
            lines.append(f"| {n} | {r['cer']:.2%} | {r['substitutions']} | {r['deletions']} | {r['insertions']} | {absent:.2%} |")
        if not selected['rescue']:lines+=['','本组未选择新规则进入内部评测，表中仅复现冻结对照。']
        if selected['rescue']:
            lines+=['','### 对 .25 门控的配对会话 bootstrap','']
            for r in bootstrap:
                if r['baseline']=='hard_025' and r['seed']==42:lines.append(f"CER 差为 {100*r['difference']:+.3f} 个百分点，95% 区间为 [{100*r['ci95'][0]:+.3f}, {100*r['ci95'][1]:+.3f}] 个百分点。")
    (public/'report.md').write_text('\n'.join(lines),encoding='utf8')
    print('STAGE5 ANALYSIS',c['version'],'selected',selected['rescue'],'rows',len(scored),flush=True)


def main():
    p=argparse.ArgumentParser();group=p.add_mutually_exclusive_group();group.add_argument('--bounded',action='store_true');group.add_argument('--raw',action='store_true');group.add_argument('--low-vad',action='store_true');a=p.parse_args()
    if a.low_vad:
        from scripts.target_benchmark.stage5_low_vad import config
        c=config()
    elif a.raw:
        from scripts.target_benchmark.stage5_raw import config
        c=config()
    elif a.bounded:
        from scripts.target_benchmark.stage5_bounded import config
        c=config()
    else:c=load_json(ROOT/CONFIG)
    analyze(c)

if __name__=='__main__':main()
