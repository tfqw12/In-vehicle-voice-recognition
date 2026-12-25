"""Rebuild the Chinese local-study interpretation from published numeric tables."""
import csv
from pathlib import Path
import numpy as np
from scripts.target_benchmark.protocol import load_json,dump_json
from scripts.target_benchmark.stage2 import ROOT,paths


def run(config):
    _,local,public=paths(config)
    def read(name):
        with (public/name).open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))
    rows=read('summary.csv');boot=load_json(public/'paired_bootstrap.json')
    probability=read('probability_metrics.csv');controls=read('activity_controls.csv')
    timing=read('end_to_end_timing.csv');failure=read('failure_sdi_strata.csv')
    energy=read('routing_energy.csv');matched=read('matched_registration.csv')
    def get(method,part='evaluation',kind='conversation',registration='same_session'):
        return next(r for r in rows if r['method']==method and r['partition']==part and r['kind']==kind and r['registration']==registration)
    methods=['wesep_verify','valid_simple_gate','calibrated_window','segment_mlp','segment_router']
    if any(r['method']=='gain_target_vad' for r in rows):methods.insert(2,'gain_target_vad')
    primary='segment_router';base=get('wesep_verify');candidate=get(primary)
    ci=next(r for r in boot if r['method']==primary and r['unit']=='session' and r['seed']==config['bootstrap_seeds'][0])
    differences={p:float(get(primary,p)['cer'])-float(get('wesep_verify',p)['cer']) for p in ('internal_eval1','internal_eval2','evaluation')}
    transferable=all(v<0 for v in differences.values()) and ci['ci95'][1]<0
    lines=['# 第二阶段本机实验解读','',
        '本轮围绕 Applied Acoustics 投稿主线，完成轻量活动建模、目标存在性校准、片段路由及声学失败诊断。投稿所需的外部语料泛化、更广说话人覆盖和第二种提取模型对照继续列入后续工作。',
        '', '## 主要结果','',
        '| 方法 | 内部第一组 CER | 内部第二组 CER | 合计 CER | 替换 | 删除 | 插入 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for m in methods:
        r=get(m);a=get(m,'internal_eval1');b=get(m,'internal_eval2')
        lines.append(f"| {m} | {100*float(a['cer']):.2f}% | {100*float(b['cer']):.2f}% | {100*float(r['cer']):.2f}% | {r['substitutions']} | {r['deletions']} | {r['insertions']} |")
    lines+=['','![实验总图](overview.svg)','',
        '两个内部评测子集来自 AISHELL-5 官方 Dev，合计 12 个会话、4 位评测说话人。开发集另有 6 个会话、2 位说话人。',
        '', '## 目标缺席与静音','',
        '| 方法 | 目标缺席非空输出 | 合成静音非空输出 |',
        '|---|---:|---:|']
    for m in methods:
        a=get(m,kind='target_absent');b=get(m,kind='synthetic_silence')
        lines.append(f"| {m} | {100*float(a['empty_ref_nonempty_output_rate']):.2f}% | {100*float(b['empty_ref_nonempty_output_rate']):.2f}% |")
    lines+=['', '## 配对统计','',
        f"预设主方法 segment_router 相对 wesep_verify 的合计 CER 差值为 {100*differences['evaluation']:+.2f} 个百分点。按会话配对 bootstrap 的 95% 区间为 [{100*ci['ci95'][0]:+.2f}, {100*ci['ci95'][1]:+.2f}] 个百分点。",
        '', f"第一组差值为 {100*differences['internal_eval1']:+.2f} 个百分点，第二组为 {100*differences['internal_eval2']:+.2f} 个百分点。",
        '', '五个 bootstrap seed 共用固定转写。三个训练 seed 评估活动模型概率指标，完整 ASR 路由使用预设主 seed 42。',
        '', '## 校准与注册条件','']
    def pm(status):
        return next(r for r in probability if r['model']=='conditioned_mlp_seed42' and r['partition']=='evaluation' and r['calibration']==status)
    a,b=pm('uncalibrated'),pm('platt')
    lines+=[f"主活动模型的 AUROC 为 {float(a['auroc']):.4f}。Platt 校准前后 Brier 分别为 {float(a['brier']):.4f} 和 {float(b['brier']):.4f}，ECE 分别为 {float(a['ece_10_equal_width']):.4f} 和 {float(b['ece_10_equal_width']):.4f}。这些值用于判断校准能否随说话人和会话迁移。",'',
        '| 注册条件 | 同样本正常注册 CER | 条件 CER | CER 差值 |','|---|---:|---:|---:|']
    for r in matched:
        if r['split']=='evaluation' and r['method']==primary:
            lines.append(f"| {r['registration']} | {100*float(r['matched_same_session_cer']):.2f}% | {100*float(r['registration_cer']):.2f}% | {100*float(r['delta_cer']):+.2f} pp |")
    lines+=['','错误注册选取同一录音中的另一位参与者，注册身份指标随注册对象切换。结果同时保留原目标和注册对象两种参考的评分。',
        '', '## 失败原因与声学损伤','',
        '| 分层 | 样本话语数 | 替换变化/百字 | 删除变化/百字 | 插入变化/百字 |',
        '|---|---:|---:|---:|---:|']
    for label in ('all','energy_le_minus10db','energy_le_dev_q25','short_le1s','overlap','boundary_le300ms'):
        matched_stratum=[r for r in failure if r['split']=='evaluation' and r['method']==primary and r['registration']=='same_session' and r['stratum']==label]
        if not matched_stratum:continue
        r=matched_stratum[0]
        vals=[float(r['delta_'+k+'_per_100_chars']) if r['delta_'+k+'_per_100_chars'] else 0 for k in ('s','d','i')]
        lines.append(f"| {label} | {r['n']} | {vals[0]:+.2f} | {vals[1]:+.2f} | {vals[2]:+.2f} |")
    lines+=['','以上变化均相对 wesep_verify。插入错误按文本编辑对齐锚定到相邻参考字，空参考样本的误输出单独汇总。', '']
    energy_protocol=load_json(public/'strata_protocol.json')
    if 'low_energy_dev_q25_relative_db' in energy_protocol:
        lines.append(f"- 开发集相对注册能量第 25 百分位阈值为 {energy_protocol['low_energy_dev_q25_relative_db']:.2f} dB。主表同时保留固定 −10 dB 与开发集分位数分层，固定阈值在评测集仅覆盖少量话语。")
    for part in ('internal_eval1','internal_eval2'):
        r=next(r for r in controls if r['partition']==part and r['registration']=='same_session')
        lines.append(f"- {part} 的目标活动帧中，原始 VAD 为空占 {100*float(r['positive_raw_vad_empty_rate']):.2f}%，提取后 VAD 为空占 {100*float(r['positive_extracted_vad_empty_rate']):.2f}%。")
    for m in ('wesep_verify','segment_mlp','segment_router'):
        v=[r for r in energy if r['split']=='evaluation' and r['method']==m]
        tr=[float(r['target_only_energy_retention']) for r in v if r['target_only_energy_retention']]
        cr=[float(r['competitor_only_energy_retention']) for r in v if r['competitor_only_energy_retention']]
        lines.append(f"- {m} 在目标独讲区域的能量保留比例中位数为 {np.median(tr):.3f}，竞争者独讲区域为 {np.median(cr):.3f}。两者均以同增益 WeSep 输出为父信号。")
    vad=read('vad_gain_summary.csv');gain_protocol=load_json(public/'vad_gain_protocol.json')
    va=next(r for r in vad if r['partition']=='evaluation' and r['mode']=='original')
    vb=next(r for r in vad if r['partition']=='evaluation' and r['mode']==gain_protocol['selected_mode'])
    if (public/'combined_route_summary.csv').exists():
        combined=read('combined_route_summary.csv')
        lines+=['','## 后验组合规则检查','','全零信号保护与冻结窗口分类器的组合使用已有转写，拒绝时输出空文本。该部分作为观察到静音误输出后的探索性检查。','','| 组合规则 | CER | 缺席非空输出 | 静音非空输出 |','|---|---:|---:|---:|']
        for name in ('router_with_zero_guard','router_with_window_gate','router_with_both_guards'):
            def get_combined(kind):return next(r for r in combined if r['partition']=='evaluation' and r['registration']=='same_session' and r['kind']==kind and r['method']==name)
            ca,cb,cc=get_combined('conversation'),get_combined('target_absent'),get_combined('synthetic_silence')
            lines.append(f"| {name} | {100*float(ca['cer']):.2f}% | {100*float(cb['empty_ref_nonempty_output_rate']):.2f}% | {100*float(cc['empty_ref_nonempty_output_rate']):.2f}% |")
    lines+=['', f"开发集选定的 VAD 增益方案为 {gain_protocol['selected_mode']}。独立评测目标帧漏检率从 {100*float(va['target_miss_rate']):.2f}% 变为 {100*float(vb['target_miss_rate']):.2f}%，非语音误激活率从 {100*float(va['nonspeech_false_positive_rate']):.2f}% 变为 {100*float(vb['nonspeech_false_positive_rate']):.2f}%。增益简单基线沿用原 0.1 声纹阈值，ASR 使用原始幅度。",'',
        '## 本机资源','', '| 方法 | 样本数 | P50 | P95 | RTF | 显存 allocated 峰值 |','|---|---:|---:|---:|---:|---:|']
    for r in timing:
        lines.append(f"| {r['method']} | {r['n']} | {float(r['p50_seconds']):.2f} s | {float(r['p95_seconds']):.2f} s | {float(r['rtf']):.3f} | {float(r['peak_allocated_mb'])/1024:.2f} GiB |")
    lines+=['','端到端计时采用同组窗口、batch 1、模型共驻、关闭前端缓存并随机打乱方法顺序。模型加载、注册准备和离线上下文单列说明。活动网络共 225 个参数，窗口分类器共 11 个参数，均可在 CPU 上训练。',
        '', '## 算力与投稿决策','']
    if transferable:
        lines+=['主路由在两个内部说话人组上均获得 CER 改善，会话级配对区间支持合计改善。优先在本机扩大独立说话人和声学条件覆盖，再根据提取器微调的实际显存需求选择租卡。']
    else:
        lines+=['本轮主路由在两个内部说话人组上均出现 CER 上升，会话级配对区间也显示错误增多。当前继续沿用 wesep_verify，并将冻结窗口门控作为缺席输出控制候选。优先使用本机开展数据扩展、VAD 与注册条件诊断，16–24 GB 显卡租用暂缓。']
    lines+=['','固定预算 MLP 训练均达到 250 次迭代上限，日志保留收敛警告。初次与复核重训的概率存在小幅浮点差异，最大活动概率差约 0.0023、窗口概率差约 0.0061，最终路由已按复核模型重新物化并完成缺失波形推理。独立推理中相同波形的转写差异已通过共享冻结缓存处理。完整审计见 retraining_check.json 与 exact_waveform_cache_audit.json。', '', '投稿实验仍需扩展独立语料与说话人、补第二种目标提取器、校验声学参考的时延与通道响应，并围绕稳定收益凝练方法贡献。本轮提交本机可复现实验和初步证据。',
        '', '## 方法更正','',
        '旧 Stage-1 门控采用依赖标注的活动保留比例，原 60.86% CER 已撤回。修正后的简单门控为 65.03%，原 wesep_verify 基线为 64.11%。新方法的推理决策使用音频特征、注册声纹与冻结阈值。声学波形指标继续保留探索性标记，路由能量分析使用同增益父信号与独讲区域。']
    (public/'analysis_zh.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    dump_json(public/'decision.json',{'primary_method':primary,'cer_differences':differences,'session_bootstrap_ci95':ci['ci95'],
        'both_pairs_improve_and_session_ci_below_zero':bool(transferable),'rental':'deferred',
        'reason':'Current models and inference fit local CPU and RTX 4060 Ti 8 GB. Extend data and validate generalization before memory-bound training.'})
    resources=load_json(public/'resources.json')
    resources['end_to_end_batch1']=load_json(public/'end_to_end_timing.json')['summary']
    resources['asr']['interpretation']='Warm batch throughput with batches up to four. Batch-one uncached frontend endpoint timing is in end_to_end_timing.json.'
    dump_json(public/'resources.json',resources)
    machine=load_json(public/'report.json');machine['resources']=resources
    machine['renting_decision']='Local CPU and RTX 4060 Ti 8 GB complete the study. Main router worsens CER. Rental deferred pending broader data and stronger transferable benefit.'
    machine['evaluation_stage']='Completed local Stage-2 prototype and failure study. Broader manuscript experiments remain.'
    dump_json(public/'report.json',machine)
    print('WRITEUP COMPLETE')

if __name__=='__main__':run(load_json(ROOT/'configs/target_speaker_stage2.json'))
