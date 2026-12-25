"""Evidence tables for development-selected sustained-cosine protection."""
from collections import defaultdict
import csv
import numpy as np
from scripts.target_benchmark.protocol import load_json,dump_json
from scripts.target_benchmark.stage2 import ROOT,score_row
from scripts.target_benchmark.stage4 import CONFIG,inputs,provenance
from scripts.target_benchmark.stage3_analysis import diagnostics
from scripts.target_benchmark.analyze import metrics,paired_bootstrap,write_csv


def read_csv(path):
    with path.open(encoding='utf8',newline='') as h:return list(csv.DictReader(h))


def analyze(c):
    base,local,public,d,x=inputs(c);selected=load_json(local/'selected.json')
    if selected['provenance']!=provenance(c,d):raise ValueError('Frozen provenance mismatch')
    examples={e['id']:e for e in load_json(ROOT/base['data_dir']/'examples.json')}
    fresh=load_json(local/'predictions_evaluation.json')
    old=[p for p in load_json(ROOT/base['results_dir']/'predictions.json') if p['split']=='evaluation']
    diagnostics(c,examples,old,[dict(p,seed=p['method'],variant='combined') for p in fresh],public)
    rows=[score_row(p,p['prediction'],examples[p['source_id']]) for p in fresh]
    prior=[score_row(p,p['prediction'],examples[p['source_id']]) for p in old if p['method'] in ('raw','wesep','wesep_verify','target_vad','nearfield','oracle_activity')]
    groups=defaultdict(list)
    for r in rows+prior:
        for part in ('evaluation',r['subset']):groups[part,r['method'],r['kind'],r['registration']].append(r)
    summary=[]
    for (part,name,kind,reg),rr in sorted(groups.items()):
        registered=sum(r['registered_reference_units'] or 0 for r in rr)
        summary.append({'partition':part,'method':name,'kind':kind,'registration':reg,**metrics(rr),
            'registered_speaker_cer':sum(r['registered_errors'] or 0 for r in rr)/registered if registered else None})
    write_csv(public/'summary.csv',summary);write_csv(public/'per_task_metrics.csv',rows)
    conversation={name:[r for r in rows+prior if r['method']==name and r['kind']=='conversation' and r['registration']=='same_session']
        for name in selected['evaluate_variants']+['wesep_verify']}
    bootstrap=[]
    for name in selected['evaluate_variants']:
        for parent in ('wesep_verify','cosine_original'):
            if name==parent:continue
            for cluster in ('session','speaker_pair'):
                for seed in c['bootstrap_seeds']:
                    result=paired_bootstrap(conversation[parent],conversation[name],cluster,base['bootstrap_replicates'],seed)
                    result['direction']=name+' minus '+parent
                    bootstrap.append({'method':name,'baseline':parent,'bootstrap_seed':seed,**result,
                        'scope':'Adaptive internal validation. Two-pair bootstrap is descriptive.'})
    dump_json(public/'paired_bootstrap.json',bootstrap)
    # Repeatability is exact for deterministic interval decisions on fixed features.
    zero=[]
    for name in selected['evaluate_variants']:
        pp=[p for p in fresh if p['method']==name and p['registration']=='same_session' and p['kind']=='conversation']
        zero.append({'method':name,'tasks':len(pp),'zero_tasks':sum(p['zero_guard'] for p in pp),
            'target_present_zero_tasks':sum(p['zero_guard'] and bool(examples[p['source_id']]['reference']) for p in pp),
            'reference_characters_in_zero_tasks':sum(score_row(p,'',examples[p['source_id']])['reference_units'] for p in pp if p['zero_guard'])})
    dump_json(public/'zero_waveform_audit.json',zero)
    # Attribute restored and newly suppressed same-gain samples to exclusive activity.
    import soundfile as sf
    from scripts.target_benchmark.stage1_analysis import mask_indices
    reference={(p['source_id'],p['registration']):p for p in fresh if p['method']=='cosine_original'}
    acoustic=[]
    for p in fresh:
        if p['method']=='cosine_original' or p['kind']!='conversation' or p['registration']!='same_session':continue
        e=examples[p['source_id']];a=sf.read(ROOT/reference[p['source_id'],p['registration']]['audio'],dtype='float32')[0]
        b=sf.read(ROOT/p['audio'],dtype='float32')[0]
        tm=mask_indices(len(a),16000,[(z['start'],z['end']) for z in e['intervals'] if z['speaker']==e['target_speaker']])
        cm=mask_indices(len(a),16000,[(z['start'],z['end']) for z in e['intervals'] if z['speaker']!=e['target_speaker']])
        for operation,changed,wave in [('restored',(a==0)&(b!=0),b),('suppressed',(a!=0)&(b==0),a)]:
            for label,m in [('target_only',tm&~cm),('competitor_only',cm&~tm),('overlap',tm&cm),('neither',~tm&~cm)]:
                region=changed&m
                acoustic.append({'method':p['method'],'source_id':p['source_id'],'subset':p['subset'],
                    'operation':operation,'activity':label,'seconds':float(np.sum(region)/16000),
                    'same_gain_squared_sample_sum':float(np.sum(np.asarray(wave[region],np.float64)**2))})
    write_csv(public/'changed_activity.csv',acoustic)
    # The fixed comparator must reproduce every earlier task hypothesis and interval.
    c3=load_json(ROOT/c['stage3_config']);earlier=load_json(ROOT/c3['local_dir']/'simple_control/all_predictions.json')
    earlier={(p['source_id'],p['registration']):p for p in earlier if p['split']=='evaluation'}
    original=[p for p in fresh if p['method']=='cosine_original']
    audit={'tasks':len(original),'interval_differences':sum(p['retained_intervals']!=earlier[p['source_id'],p['registration']]['retained_intervals'] for p in original),
        'transcript_differences':sum(p['prediction']!=earlier[p['source_id'],p['registration']]['prediction'] for p in original)}
    dump_json(public/'baseline_reproduction.json',audit)
    if audit['interval_differences'] or audit['transcript_differences']:raise ValueError('Original comparator reproduction failed')
    # Deletion-rate intervals use the same session clusters as the corpus comparison.
    utterances=read_csv(public/'utterance_sdi.csv');stratum_boot=[]
    frozen=load_json(ROOT/load_json(ROOT/c['stage2_config'])['public_dir']/'strata_protocol.json')
    from scripts.target_benchmark.analyze import utterance_features
    ff={}
    for e in examples.values():
        if e['split']=='evaluation' and e['kind']=='conversation':
            ff.update({f['utterance_id']:f for f in utterance_features(e)})
    by=defaultdict(lambda:defaultdict(lambda:{'reference_units':0,'errors':0}))
    for u in utterances:
        if u['registration']!='same_session':continue
        f=ff[u['utterance_id']]
        labels=['all']
        if f['duration']<=1:labels.append('short_le_1s')
        if f['relative_to_enrollment_db']<=frozen['low_energy_dev_q25_relative_db']:labels.append('energy_le_dev_q25')
        if f['boundary_within_300ms']:labels.append('overlap_boundary_le_300ms')
        for label in labels:
            z=by[u['seed'],label][u['source_id']]
            z.update(source_id=u['source_id'],session=examples[u['source_id']]['session'])
            z['reference_units']+=int(u['reference_units']);z['errors']+=int(u['deletions'])
    for name in selected['evaluate_variants']:
        if name=='cosine_original':continue
        for label in ('all','short_le_1s','energy_le_dev_q25','overlap_boundary_le_300ms'):
            a=list(by['cosine_original',label].values());b=list(by[name,label].values())
            for seed in c['bootstrap_seeds']:
                stratum_boot.append({'method':name,'stratum':label,'bootstrap_seed':seed,
                    'metric':'D/reference difference relative to cosine_original',
                    **paired_bootstrap(a,b,'session',base['bootstrap_replicates'],seed),
                    'direction':name+' minus cosine_original'})
    dump_json(public/'deletion_bootstrap.json',stratum_boot)
    print('STAGE4 ANALYSIS COMPLETE',len(rows),flush=True)
    return summary,bootstrap


def error_plot(public,summary,names):
    import html
    colors={'substitutions':'#4e79a7','deletions':'#e15759','insertions':'#f2b134'}
    data=[next(r for r in summary if r['method']==n and r['partition']=='evaluation' and r['kind']=='conversation' and r['registration']=='same_session') for n in names]
    width=940;height=140+75*len(data);left=240;scale=6
    svg=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<g font-family="Arial,sans-serif" fill="#202124">',
        '<text x="24" y="30" font-size="19">Target-speaker error decomposition</text>',
        '<text x="24" y="53" font-size="12">Adaptive internal validation, 12 sessions, 8,336 reference characters</text>']
    for t in range(0,101,20):
        xx=left+t*scale
        svg += [f'<line x1="{xx}" x2="{xx}" y1="75" y2="{height-60}" stroke="#e5e7eb"/>',f'<text x="{xx}" y="{height-40}" font-size="11" text-anchor="middle">{t}</text>']
    for i,r in enumerate(data):
        yy=90+i*75;xx=left;ref=float(r['reference_units'])
        svg.append(f'<text x="{left-12}" y="{yy+22}" text-anchor="end" font-size="13">{html.escape(r["method"])}</text>')
        for k,color in colors.items():
            value=100*float(r[k])/ref;ww=value*scale
            svg.append(f'<rect x="{xx:.3f}" y="{yy}" width="{ww:.3f}" height="34" fill="{color}"/>')
            if ww>35:svg.append(f'<text x="{xx+ww/2:.3f}" y="{yy+22}" text-anchor="middle" font-size="12" fill="white">{value:.1f}</text>')
            xx+=ww
        svg.append(f'<text x="{xx+9:.3f}" y="{yy+22}" font-size="13">CER {100*float(r["cer"]):.2f}%</text>')
    for i,(key,color) in enumerate(colors.items()):
        xx=left+i*180;svg += [f'<rect x="{xx}" y="{height-22}" width="12" height="12" fill="{color}"/>',f'<text x="{xx+19}" y="{height-12}" font-size="12">{key.title()}</text>']
    svg+=['</g></svg>'];(public/'error_breakdown.svg').write_text('\n'.join(svg)+'\n',encoding='utf8')


def report(c):
    base,local,public,d,x=inputs(c);selected=load_json(local/'selected.json');summary=read_csv(public/'summary.csv')
    def get(name,kind='conversation',part='evaluation',reg='same_session'):
        return next(r for r in summary if r['method']==name and r['partition']==part and r['kind']==kind and r['registration']==reg)
    def pc(value):return f'{100*float(value):.2f}%'
    names=['wesep_verify']+selected['evaluate_variants'];primary=selected['primary'];original=get('cosine_original');target=get(primary)
    lines=['# 持续余弦门控保护实验','','## 协议与选择','',
        '本轮十二组候选只在开发校准会话 002、012、013 的同会话注册任务中选择。边界、持续时长、余弦阈值、邻近高置信声纹证据，以及短 VAD 岛和相对低能量保护均预先写入配置。',
        '保护操作仅恢复已验证父波形中的样本。完整上游门控已置零的目标语音保留为独立失败项。短 VAD 岛与低能量规则使用可观测特征，诊断分层使用参考和近场录音。',
        '主选择要求总删除、短语音删除和低能量删除均低于或持平原规则，允许开发 CER 上升至多 0.5 个百分点，目标缺席非空率上升至多 5 个百分点。目标函数为 CER 加 0.05 倍缺席非空率和 0.01 倍静音非空率。次选择使用同一目标函数，保留删除条件之外的敏感性结果。',
        f"主选择为 {primary}，次选择为 {selected['efficacy_secondary']}。完整候选结果见 development_summary.csv。",'',
        '两个内部评测组在前期研究中已有多次观察。本轮冻结配置后统一评测，结果属于自适应研究中的内部验证，新身份和新数据确认仍待完成。',
        '', '## 内部验证结果','','| 方法 | CER | S | D | I | eval1 CER | eval2 CER | 缺席非空率 |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for name in names:
        r=get(name)
        lines.append(f"| {name} | {pc(r['cer'])} | {r['substitutions']} | {r['deletions']} | {r['insertions']} | {pc(get(name,part='internal_eval1')['cer'])} | {pc(get(name,part='internal_eval2')['cer'])} | {pc(get(name,'target_absent')['empty_ref_nonempty_output_rate'])} |")
    lines+=['','## 短语音与低能量删除','','| 方法 | 全部 D | 短语音 D | 低能量 D | 重叠边界 D |','|---|---:|---:|---:|---:|']
    strata=read_csv(public/'failure_strata.csv')
    for name in selected['evaluate_variants']:
        rr=[r for r in strata if r['seed']==name and r['partition']=='evaluation' and r['registration']=='same_session']
        vals=[next(r['deletions'] for r in rr if r['stratum']==z) for z in ('all','short_le_1s','energy_le_dev_q25','overlap_boundary_le_300ms')]
        lines.append('| '+name+' | '+' | '.join(vals)+' |')
    lines+=['','## 结果判断','',
        '主保护方案的开发改善未在内部评测复现。原规则继续作为保留目标语音的基线，阈值 0.25 保留为更强抑制的性能候选，原项目默认参数保持原样。',
        '高置信邻域保护累计恢复目标独讲约 2.47 秒、竞争者独讲约 10.25 秒。两秒声纹上下文与时间扩展可能将相邻竞争语音一起恢复，这与插入增加的方向一致。此处给出机制线索，因果解释仍依赖后续对照。',
        '阈值 0.25 相对原规则额外抑制目标独讲约 30.92 秒、竞争者独讲约 87.13 秒和重叠约 18.46 秒。删除增加与更强抑制同时出现。时间为任务累计值，同一录音上的不同目标任务分别计入。',
        'deletion_bootstrap.json 给出删除率差值的分层置信区间。短语音和低能量保护的效果需结合这些区间评估。软衰减后续实验保存在 soft_followup 子目录，其提出时间晚于本阶段内部评测。']
    lines+=['','各分层相互交叉。短语音阈值为参考时长 1 秒，低能量阈值复用第二阶段开发 q25。逐话语 S/D/I 由文本编辑对齐归因，空目标参考的插入保留在全窗口统计。',
        '', '## 不确定性与注册变化','',
        'paired_bootstrap.json 包含五个随机 seed 的会话聚类和说话人对聚类重采样。确定性规则复用固定特征和转写，bootstrap seed 衡量区间估计的蒙特卡洛敏感性。训练随机性沿用上一阶段三种子对照。',
        'matched_registration.csv 提供同一音频子集上的短注册、跨会话、加噪和错误注册比较。错误注册同时保留原目标和注册身份 CER。routing_energy.csv 使用同增益父波形，在目标独讲和竞争者独讲区间量化新增门控。',
        '', '## 本机资源与后续决策','']
    timing=public/'end_to_end_timing.csv'
    if timing.exists():
        lines+=['| 方法 | P50 秒 | P95 秒 | RTF | allocated GiB | reserved GiB |','|---|---:|---:|---:|---:|---:|']
        for r in read_csv(timing):lines.append(f"| {r['method']} | {float(r['p50_seconds']):.3f} | {float(r['p95_seconds']):.3f} | {float(r['rtf']):.3f} | {float(r['peak_allocated_mb'])/1024:.2f} | {float(r['peak_reserved_mb'])/1024:.2f} |")
        lines+=['','计时为配对 12 会话、batch 1、模型常驻的独立运行，包含读盘、提取、无缓存前端、门控和 ASR。注册预先计算，离线说话人上下文为 2 秒。计时转写独立于冻结质量缓存。']
    error_plot(public,summary,names)
    lines+=['','![Error decomposition](error_breakdown.svg)']
    delta=100*(float(target['cer'])-float(original['cer']))
    lines+=['',f'主方案相对原持续门控的内部 CER 变化为 {delta:+.3f} 个百分点。后续优先级依据删除分层、缺席控制和两个内部组的一致性联合判断。',
        '', '本轮规则和特征复用适配 RTX 4060 Ti 8 GB。当前结果支持继续开展低算力独立验证，算力租用暂缓。论文主张还需新说话人与独立条件、相关工作定位和额外架构验证。',
        '', '## 复现与公开范围','',
        '使用 scripts/run_target_stage4.sh 依次完成开发实验、冻结选择、评测、诊断与计时。音频、参考、转写、embedding、模型和缓存保留于忽略的本地目录。公开配置、源码、协议和无原文指标。']
    (public/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    dump_json(public/'report.json',{'selected':selected,'summary':summary,'primary_delta_cer':delta/100,
        'gpu_rental':'Deferred. Current rules and existing models fit the local 8-GB GPU.',
        'submission_status':'Exploratory internal evidence. Fresh independent validation pending.'})
    energy=read_csv(public/'routing_energy.csv');energy_summary=[]
    for name in selected['evaluate_variants']:
        z={'method':name}
        for key in ('target_only_energy_retention','competitor_only_energy_retention'):
            values=[float(r[key]) for r in energy if r['seed']==name and r[key]]
            z[key+'_valid_windows']=len(values);z[key+'_mean']=float(np.mean(values)) if values else None
        energy_summary.append(z)
    write_csv(public/'energy_summary.csv',energy_summary)
    dump_json(public/'decision.json',{'primary':primary,'primary_internal_cer_improved':float(target['cer'])<float(original['cer']),
        'project_default_config_changed':False,'stronger_suppression_candidate':'cosine_025',
        'primary_protection_status':'Development benefit failed to reproduce. Retain as negative result.',
        'secondary_status':'Lower internal CER on both pairs with increased deletion. Preserve tradeoff.',
        'next_priority':'Independent identities and acoustic conditions, and upstream verified-extraction deletion.',
        'gpu_rental':'Deferred. Current measured inference fits local 8-GB GPU.'})
    resources=[]
    for path in sorted(local.rglob('asr_run_*.json')):
        r=load_json(path)
        resources.append({'experiment':'soft_followup' if path.parent.name=='soft_followup' else 'hard_protection',
            'batch_size':4,'fresh_unique_inputs':r['fresh_unique_inputs'],
            'inferred_waveforms_with_cached_batch_context':r['inferred_waveforms_including_cached_context'],
            'run_wall_seconds':r['run_wall_seconds'],'model_load_seconds':r['model_load_seconds'],
            'asr_only_peak_allocated_mb':r['peak_allocated_mb'],'asr_only_peak_reserved_mb':r['peak_reserved_mb'],
            'scope':'Frozen frontend waveforms. ASR-only quality inference, separate from uncached end-to-end timing.'})
    write_csv(public/'quality_inference_resources.csv',resources)
    c3=load_json(ROOT/c['stage3_config']);master=read_csv(ROOT/c3['public_dir']/'experiment_master_table.csv')
    write_csv(public/'experiment_master_table.csv',master+read_csv(public/'summary.csv'))
    print('STAGE4 REPORT COMPLETE',flush=True)


def main():
    c=load_json(ROOT/CONFIG);analyze(c);report(c)

if __name__=='__main__':main()
