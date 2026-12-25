"""Consolidated Stage-5 evidence and explicit local-compute stopping decision."""
from __future__ import annotations
import csv
from collections import defaultdict
from scripts.target_benchmark.protocol import ROOT,load_json,dump_json
from scripts.target_benchmark.stage2 import paths
from scripts.target_benchmark.stage5_raw import config as raw_config
from scripts.target_benchmark.stage5_low_vad import config as low_config
from scripts.target_benchmark.stage4_analysis import error_plot
from scripts.target_benchmark.analyze import write_csv


def read_csv(path):
    with path.open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))


def main():
    rc=raw_config();lc=low_config();base,rl,rp=paths(rc);_,ll,lp=paths(lc);public=rp.parent
    rs=load_json(rl/'selected.json');ls=load_json(ll/'selected.json')
    rrows=read_csv(rp/'summary.csv');lrows=read_csv(lp/'summary.csv')
    methods=[('cosine_original',rp,rrows),('hard_025',rp,rrows)]
    if rs['rescue']:methods.append((rs['rescue'],rp,rrows))
    if ls['rescue']:methods.append((ls['rescue'],lp,lrows))
    rows=[];fig=[]
    for name,directory,summary in methods:
        r=next(r for r in summary if r['partition']=='evaluation' and r['kind']=='conversation' and r['registration']=='same_session' and r['method']==name)
        fig.append({k:float(v) if k in ('reference_units','substitutions','deletions','insertions','cer') else v for k,v in r.items()})
        strata=read_csv(directory/'failure_strata.csv')
        short=next(z for z in strata if z['phase']=='evaluation' and z['method']==name and z['stratum']=='short_le_1s')
        low=next(z for z in strata if z['phase']=='evaluation' and z['method']==name and z['stratum']=='energy_le_dev_q25')
        absent=next(z for z in summary if z['partition']=='evaluation' and z['method']==name and z['kind']=='target_absent' and z['registration']=='same_session')
        row=dict(method=name,cer=float(r['cer']),substitutions=int(r['substitutions']),deletions=int(r['deletions']),insertions=int(r['insertions']),short_deletions=int(short['deletions']),short_s_plus_d=int(short['deletions'])+int(short['substitutions']),low_deletions=int(low['deletions']),low_s_plus_d=int(low['deletions'])+int(low['substitutions']),absent_nonempty=float(absent['empty_ref_nonempty_output_rate']))
        for split in ('internal_eval1','internal_eval2'):row[split+'_cer']=float(next(z['cer'] for z in summary if z['partition']==split and z['method']==name and z['kind']=='conversation' and z['registration']=='same_session'))
        timing=load_json(directory/'end_to_end_timing.json')
        t=next(t for t in timing['summary'] if t['method']==name);row.update({k:t[k] for k in ('p50_seconds','p95_seconds','rtf','peak_allocated_mb','peak_reserved_mb')})
        rows.append(row)
    write_csv(public/'experiment_table.csv',rows);error_plot(public,fig,[r['method'] for r in rows])
    boots=[]
    for c,local,pub in [(rc,rl,rp),(lc,ll,lp)]:
        selected=load_json(local/'selected.json')
        if selected['rescue']:
            a=[r for r in load_json(pub/'paired_bootstrap.json') if r['baseline']=='hard_025']
            boots.append(dict(method=selected['rescue'],all_five_cer_intervals_negative=all(r['ci95'][1]<0 for r in a),seed42=next(r for r in a if r['seed']==42)))
    decision=dict(stop_new_candidate_search=True,start_manuscript_structure=True,independent_confirmation_pending=True,rent_larger_gpu_now=False,
        reason='Development-selected raw fallback improves adaptive internal CER and short/low-energy deletion. Local memory measured below the installed 8GiB capacity. Freeze methods and prioritize independent validation plus paper evidence.',
        scope='Official AISHELL-5 Dev internal subsets. Two evaluation speaker pairs. Repeated inspection and sequential development expansion disclosed.',
        bootstrap=boots,default_parameters_changed=False,author_guides='Official full text remains unverified after 403 and empty-body retries.')
    dump_json(public/'decision.json',decision)
    lines=['# Stage 5 结果与研究推进决策','','## 当前决定','',
        '本轮停止扩展新的门控候选，冻结已经开发选择的方法，转入独立确认设计和论文结构整理。现有实验均在本机 RTX 4060 Ti 8 GB 完成，暂缓租用更大显存设备。',
        '现有结果形成了可写入论文的内部证据链，后续应补充独立身份、独立环境或额外提取器的确认。本文保留所有负结果，部署默认值保持原样。','',
        '## 冻结方法的内部主表','',
        '| 方法 | CER | S | D | I | 短语音 D | 低能量 D | 目标缺席非空 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:lines.append(f"| {r['method']} | {r['cer']:.2%} | {r['substitutions']} | {r['deletions']} | {r['insertions']} | {r['short_deletions']} | {r['low_deletions']} | {r['absent_nonempty']:.2%} |")
    lines+=['','评测共有 192 个同会话对话任务、8,336 字，注册压力与控制条件另外保存在逐任务表。短语音 348 字，低能量 221 字。','',
        '## 错误类型与波形恢复','',
        '| 方法 | 短语音 S+D | 低能量 S+D | eval1 CER | eval2 CER |','|---|---:|---:|---:|---:|']
    for r in rows:lines.append(f"| {r['method']} | {r['short_s_plus_d']} | {r['low_s_plus_d']} | {r['internal_eval1_cer']:.2%} | {r['internal_eval2_cer']:.2%} |")
    lines+=['','开发阶段原始混合回退的低能量删除下降七字，同时替换增加七字，相关低能量区间保留能量保持固定。后续低 VAD 组因此在开发选择中增加了 S+D 与实际样本恢复要求。四轮候选依次扩展的顺序完整保留。','',
        '## 会话聚类统计','']
    for b in boots:
        r=b['seed42'];lines.append(f"- `{b['method']}` 相对 .25 门控的 CER 差为 {100*r['difference']:+.3f} 个百分点，seed 42 的 95% 区间为 [{100*r['ci95'][0]:+.3f}, {100*r['ci95'][1]:+.3f}]。五个 bootstrap 种子区间全部低于零的检查结果为 `{b['all_five_cer_intervals_negative']}`。")
    lines+=['','原始 VAD 回退为先行开发选中的主实验。低阈值 VAD 属于后续灵敏度消融，相对 .25 门控的 CER 区间跨过零，且 internal_eval2 略有退步。它呈现了较低删除与较高替换、插入之间的权衡。',
        'bootstrap 种子用于采样敏感性分析，当前规则属于确定性推理。方法训练随机种子实验另行保存于 Stage 3。两个评测身份对、内部评测多次查看、开发候选适应性扩展，以及低能量样本较少，均随结果披露。','',
        '## 本机端到端成本','',
        '| 方法 | P50 秒 | P95 秒 | RTF | allocated GiB | reserved GiB |','|---|---:|---:|---:|---:|---:|']
    for r in rows:lines.append(f"| {r['method']} | {r['p50_seconds']:.3f} | {r['p95_seconds']:.3f} | {r['rtf']:.3f} | {r['peak_allocated_mb']/1024:.2f} | {r['peak_reserved_mb']/1024:.2f} |")
    lines+=['','每组使用十二个评测会话的第一条对话，批量一，含磁盘、真实提取、未缓存特征和识别，注册声纹提前计算。模型加载另列。两套三方法计时独立测量，共用同一十二条音频，主表对照采用原始 VAD 组的运行。离线两秒声纹上下文与整岛前瞻保留在协议中。','',
        '## 指南与投稿准备','',
        'Applied Acoustics、Digital Signal Processing、Speech Communication 的官方入口均已重试。完整作者指南正文仍待获取。曾有进度消息误报读取成功，相关期刊范围和收费信息已撤回。详见 `docs/JOURNAL_AUTHOR_GUIDES.md`。','',
        '建议以有限回退缓解目标语音过抑制作为当前论文主线，使用真实识别、目标缺席、注册失配、层级失败定位和成本测量组织证据。接下来优先开展冻结方法的独立确认，摘要和投稿文件格式等待官方指南正文后逐项映射。','']
    lines+=['','## 局部恢复与文本对齐核对','','| 方法 | 分层 | 实际恢复话语数 | 恢复组 ΔD | 恢复组 ΔS | 恢复组 Δ(S+D) |','|---|---|---:|---:|---:|---:|']
    for c,local,pub in [(rc,rl,rp),(lc,ll,lp)]:
        audit=pub/'stratum_recovery_audit.csv'
        if not audit.exists():continue
        for r in read_csv(audit):
            if r['phase']=='evaluation' and r['cohort']=='local_waveform_recovered' and r['stratum'] in ('short_le_1s','low_energy'):
                lines.append(f"| {r['method']} | {r['stratum']} | {r['utterances']} | {int(r['delta_deletions']):+d} | {int(r['delta_substitutions']):+d} | {int(r['delta_s_plus_d']):+d} |")
    lines+=['','局部恢复组使用标注时间区间内的精确非零样本检查。局部波形保持原样的话语单独归组，以观察窗口其他音频改变和文本编辑对齐造成的分数变化。低能量分层样本较少，其 bootstrap 区间随结果单列。','']
    lines+=['','## 继续保留的风险与独立确认重点','',
        '原始回退相对 .25 门控降低了总删除和两个重点分层的删除。与 .2 原规则相比，主回退的短语音删除仍多五字，低能量删除减少九字。低阈值 VAD 在两个重点分层有更低删除，整体 CER 的稳定性较弱。',
        '目标缺席非空率仍为 37.5%。错误注册使用录音中另一位实际在场的参与者，其输出更加贴近被注册竞争者。无关且缺席身份的错误注册继续保留为独立确认条件。',
        '原始回退会引入混合声源，其竞争者恢复秒数和插入增加随活动归因表公开。短语音和低能量重点分层较小，需结合局部实际恢复、S+D、窗口级 CER 和配对区间共同解释。','']
    report='\n'.join(lines);(public/'report.md').write_text(report,encoding='utf8');(ROOT/'docs/STAGE5_DECISION.md').write_text(report,encoding='utf8')
    print('STAGE5 DECISION',decision,flush=True)

if __name__=='__main__':main()
