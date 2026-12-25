"""Build a measured Stage-3 report and an evidence-linked manuscript scaffold."""
import csv
import html
from pathlib import Path
import numpy as np
from scripts.target_benchmark.protocol import load_json,dump_json
from scripts.target_benchmark.stage2 import ROOT,paths


def read_csv(path):
    with path.open(encoding='utf8',newline='') as h:return list(csv.DictReader(h))


def pct(x):return f'{100*float(x):.2f}%'


def main():
    c=load_json(ROOT/'configs/target_speaker_stage3.json');base,local,public=paths(c)
    d=load_json(public/'decision.json');selected=load_json(public/'selected.json')
    rows=read_csv(public/'summary.csv')+read_csv(public/'zero_guard_summary.csv')+read_csv(public/'simple_control'/'summary.csv')
    def get(method,kind='conversation',part='evaluation',reg='same_session'):
        return next(r for r in rows if r['method']==method and r['partition']==part and r['kind']==kind and r['registration']==reg)
    prior=read_csv(ROOT/load_json(ROOT/c['stage2_config'])['public_dir']/'summary.csv')
    rows += [r for r in prior if r['method'] in ('valid_simple_gate','calibrated_window','gain_target_vad','segment_mlp','segment_router')]
    names=['raw','target_vad','wesep','wesep_verify','segment_router','wesep_verify_zero_guard','cosine_run_zero_guard']+['stage3_combined_seed'+str(s) for s in c['training_seeds']]
    lines=['# 第三阶段实验报告','','## 结论','',
        f"三种子平均 CER 为 {pct(d['mean_cer'])}，样本标准差为 {100*d['sample_sd_cer']:.3f} 个百分点，极差为 {100*d['cer_range']:.3f} 个百分点。",
        f"三种子学习路由的预先固定效果筛选结果为{'通过' if d['local_effectiveness_screen_passed'] else '尚有条件未满足'}。本轮使用本机 CPU 与 RTX 4060 Ti 8 GB，显卡租用继续暂缓。",
        '', '两个内部评测说话人组已在前两阶段被观察。本轮拟合与选择仅使用开发集，当前评测属于迭代研究中的内部验证。后续投稿仍需补充新说话人与独立条件验证。',
        '', '## 完整转写结果','','| 方法 | CER | S | D | I | eval1 CER | eval2 CER |','|---|---:|---:|---:|---:|---:|---:|']
    simple=get('cosine_run_zero_guard')
    lines.insert(5,f"补充探索对照中，简单余弦持续门控的 CER 为 {pct(simple['cer'])}，相对原基线下降 {100*(float(get('wesep_verify')['cer'])-float(simple['cer'])):.3f} 个百分点。该规则的收益大于当前三种子学习路由，仍需在新身份数据上验证。")
    for name in names:
        r=get(name);a=get(name,part='internal_eval1');b=get(name,part='internal_eval2')
        lines.append(f"| {name} | {pct(r['cer'])} | {r['substitutions']} | {r['deletions']} | {r['insertions']} | {pct(a['cer'])} | {pct(b['cer'])} |")
    lines+=['','评测包含 192 个同会话注册长对话目标任务、8,336 个参考字符。两个目标任务可共享同一段混合录音。三种子完整评测覆盖 4,104 个路由与消融任务，开发集候选筛选覆盖 2,376 个任务。任务数包含共享录音与重复配置。',
        '', '## 目标缺席与静音控制','','| 方法 | 目标缺席非空率 | 目标缺席输出字/分钟 | 合成静音非空率 |','|---|---:|---:|---:|']
    for name in names[3:]:
        a=get(name,'target_absent');b=get(name,'synthetic_silence')
        lines.append(f"| {name} | {pct(a['empty_ref_nonempty_output_rate'])} | {float(a['empty_ref_characters_per_minute']):.2f} | {pct(b['empty_ref_nonempty_output_rate'])} |")
    lines+=['','三种子学习路由在目标缺席控制上的全部非空率降幅已由精确静音保护对照获得。简单余弦规则进一步降低了该控制集上的非空率。','','简单余弦规则对照移除学习概率条件，沿用同一余弦上限、持续时间、边界保护和静音保护。该对照在观察第三阶段主结果后加入，结果属于补充探索分析。另外 522 个开发校准与内部评测任务包含注册失配条件。','','精确静音保护对照仅在已验证波形的全部 float32 样本均为零时输出空文本。该对照将跳过全零音频的收益与学习门控的收益分开。',
        '', '## 三种子训练与开发集选择','','| seed | 训练迭代 | 训练秒数 | 收敛停止条件 | 全窗口阈值 | 片段阈值 |','|---|---:|---:|---|---:|---:|']
    training=load_json(public/'training_resources.json')
    for r in training:
        p=selected['seeds'][str(r['seed'])]['policy']
        lines.append(f"| {r['seed']} | {r['iterations']} | {r['fit_seconds']:.3f} | {'满足' if r['converged'] else '待检查'} | {p['window_cut']} | {p['segment_cut']} |")
    lines+=['','收敛记录依据 sklearn 的迭代停止条件。三组均使用 16 隐藏单元、alpha 1 与最多 2,000 次迭代。对冻结特征重新拟合的全部帧级及窗口级概率与首轮逐元素一致，复核范围为同一 WSL 环境与四个 BLAS 线程。',
        '', '三个种子的开发集选择均将全窗口阈值设为零，因此 combined 与 segment_only 路由相同。window_only 对应精确静音保护对照。这个结果已保留在消融表中。',
        '', '## Bootstrap 与学习部分贡献','','| seed | 相对原基线 CER 差/百分点 | session bootstrap 95% CI | 相对静音保护基线 CER 差/百分点 |','|---|---:|---|---:|']
    boots=load_json(public/'paired_bootstrap.json');guard_boot=load_json(public/'learning_vs_zero_guard.json')
    for seed in c['training_seeds']:
        r=next(b for b in boots if b['training_seed']==seed and b['variant']=='combined' and b['bootstrap_seed']==c['bootstrap_seeds'][0])
        g=next(b for b in guard_boot if b['training_seed']==seed and b['bootstrap_seed']==c['bootstrap_seeds'][0])
        lines.append(f"| {seed} | {100*r['difference']:+.3f} | [{100*r['ci95'][0]:+.3f}, {100*r['ci95'][1]:+.3f}] | {100*g['difference']:+.3f} |")
    simple_boot=load_json(public/'simple_control/baseline_comparison.json')
    sr=next(r for r in simple_boot if r['baseline']=='wesep_verify' and r['unit']=='session' and r['bootstrap_seed']==c['bootstrap_seeds'][0])
    lines+=['',f"简单余弦规则相对原基线的 CER 差为 {100*sr['difference']:+.3f} 个百分点，session bootstrap 95% CI 为 [{100*sr['ci95'][0]:+.3f}, {100*sr['ci95'][1]:+.3f}] 个百分点。该结果保留探索性标记。"]
    veto=read_csv(public/'simple_control/probability_veto_diagnostic.csv')
    for r in veto:
        if r['training_seed']==str(c['primary_seed']) and r['partition']=='evaluation' and r['frame_target_label']=='0':
            lines+=['',f"在简单规则实际移除区域内的非目标标签帧上，主种子有 {pct(r['fraction_probability_ge_selected_cut'])} 的活动概率高于或等于 0.3。这个门槛保留了这些弱声纹证据区域，解释了当前学习规则相对简单规则的抑制不足。"]
    lines+=['','每组使用 5 个 bootstrap seed，每次重采样保留整会话。12 个会话来自两对评测说话人，同一说话人跨会话的相关性和有限身份覆盖需要在结论中保留。种子间方差与重采样方差分别报告。',
        '', '## 失败模式','','| seed | 分层 | 话语数 | 参考字符 | ΔS/百字 | ΔD/百字 | ΔI/百字 |','|---|---|---:|---:|---:|---:|']
    failure=read_csv(public/'failure_strata.csv')
    for r in failure:
        if r['partition']=='evaluation' and r['registration']=='same_session' and r['stratum'] in ('all','short_le_1s','energy_le_dev_q25','overlap_boundary_le_300ms'):
            lines.append(f"| {r['seed']} | {r['stratum']} | {r['utterances']} | {r['reference_units']} | {float(r['delta_substitutions_per_100_chars']):+.2f} | {float(r['delta_deletions_per_100_chars']):+.2f} | {float(r['delta_insertions_per_100_chars']):+.2f} |")
    lines+=['','### 简单余弦规则的补充失败分析','','| 分层 | 话语数 | 参考字符 | ΔS/百字 | ΔD/百字 | ΔI/百字 |','|---|---:|---:|---:|---:|---:|']
    for r in read_csv(public/'simple_control/failure_strata.csv'):
        if r['partition']=='evaluation' and r['registration']=='same_session' and r['stratum'] in ('all','short_le_1s','energy_le_dev_q25','overlap_boundary_le_300ms'):
            lines.append(f"| {r['stratum']} | {r['utterances']} | {r['reference_units']} | {float(r['delta_substitutions_per_100_chars']):+.2f} | {float(r['delta_deletions_per_100_chars']):+.2f} | {float(r['delta_insertions_per_100_chars']):+.2f} |")
    lines+=['','简单规则在全窗口计数中减少 702 次插入，同时增加 233 次删除。短语音和低能量话语的删除增加仍需重点处理。空目标参考窗口的插入保留在窗口指标中，逐话语表覆盖带参考字符的话语。']
    lines+=['','上表差值相对同注册条件的 wesep_verify。插入归因使用参考文本编辑对齐。低能量阈值复用开发集 q25，SIR 与重叠比例分层见 sir_overlap_strata.csv。注册失配的匹配子集比较见 matched_registration.csv，错误注册同时保留原目标与注册身份评分。',
        '', '## 同增益能量保留','','| seed | 目标独讲能量保留中位数 | 竞争者独讲能量保留中位数 |','|---|---:|---:|']
    energy=read_csv(public/'routing_energy.csv')
    for seed in c['training_seeds']:
        rr=[r for r in energy if int(r['seed'])==seed]
        vals=[[float(r[k]) for r in rr if r[k]] for k in ('target_only_energy_retention','competitor_only_energy_retention')]
        med=[f'{np.median(v):.4f}' if v else 'NA' for v in vals]
        lines.append(f'| {seed} | {med[0]} | {med[1]} |')
    simple_energy=read_csv(public/'simple_control/routing_energy.csv')
    med=[]
    for key in ('target_only_energy_retention','competitor_only_energy_retention'):
        vals=[float(r[key]) for r in simple_energy if r[key]]
        med.append(f'{np.median(vals):.4f}' if vals else 'NA')
    lines.append(f'| cosine rule | {med[0]} | {med[1]} |')
    target_values=[float(r['target_only_energy_retention']) for r in simple_energy if r['target_only_energy_retention']]
    competitor_values=[float(r['competitor_only_energy_retention']) for r in simple_energy if r['competitor_only_energy_retention']]
    lines+=['',f"简单规则的目标独讲能量保留均值为 {np.mean(target_values):.4f}，P10 为 {np.percentile(target_values,10):.4f}，有效窗口数 {len(target_values)}/192。竞争者独讲保留均值为 {np.mean(competitor_values):.4f}，有效窗口数 {len(competitor_values)}/192。父波形对应区域能量为零时记为 NA。"]
    lines+=['','能量比以同一份已冻结 wesep_verify 为父波形，仅在目标独讲和竞争者独讲区域统计，反映新增门控造成的变化。',
        '', '## 延迟与显存','','| 方法 | 样本数 | P50 秒 | P95 秒 | RTF | allocated 峰值 GiB | reserved 峰值 GiB |','|---|---:|---:|---:|---:|---:|---:|']
    for r in read_csv(public/'end_to_end_timing.csv'):
        lines.append(f"| {r['method']} | {r['n']} | {float(r['p50_seconds']):.3f} | {float(r['p95_seconds']):.3f} | {float(r['rtf']):.3f} | {float(r['peak_allocated_mb'])/1024:.2f} | {float(r['peak_reserved_mb'])/1024:.2f} |")
    lines+=['','上表保留与第二阶段一致的上游后端设置。显存峰值受到卷积 workspace 与执行顺序影响，容量规划取本次观察到的最大值。','','### 简单规则独立计时','','| 方法 | P50 秒 | P95 秒 | RTF | allocated 峰值 GiB |','|---|---:|---:|---:|---:|']
    for r in read_csv(public/'simple_control/end_to_end_timing.csv'):
        lines.append(f"| {r['method']} | {float(r['p50_seconds']):.3f} | {float(r['p95_seconds']):.3f} | {float(r['rtf']):.3f} | {float(r['peak_allocated_mb'])/1024:.2f} |")
    lines+=['','简单规则计时使用单独的配对运行，将 cudnn benchmark 关闭并启用 deterministic 卷积选择。上表与三种子计时的后端设置分别记录，各自的配对基线随表提供。']
    lines+=['','计时使用同一组 12 个内部评测会话窗口，batch 1，模型常驻，方法顺序随机。波形读取、无前端缓存的特征计算、提取、门控与 ASR 纳入计时，注册向量预先准备。该流程使用离线 2 秒说话人上下文。',
        '', '## 推进条件检查','']
    for k,v in d['checks'].items():lines.append(f"- {k} 为 {'满足' if v else '待补强'}。")
    lines+=['','本地效果筛选采用本轮预先固化的研究推进标准。论文投稿的工作还包括新说话人独立验证、第二种提取器对照、声学参考对齐与通道检查，以及贡献定位和文献对比。',
        '', '## 开源复现','',
        '运行 bash scripts/run_target_stage3.sh。先完成基础基准及 Stage-2 特征准备。配置、候选选择记录、三种子指标、完整性校验和文本无关诊断随代码发布。录音、原始文本、声纹向量、训练头与本地缓存保留在忽略目录。',
        '', '本次尝试访问 Applied Acoustics 官方作者指南时，检索工具返回空结果。当前文档保留为研究证据稿，期刊最新格式与投稿材料清单等待官方指南核验。']
    (public/'analysis_zh.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    draft=['# Manuscript evidence scaffold','','Working venue is Applied Acoustics. This file contains measured methods and results for revision. Journal-specific formatting and current submission checklist await official-guide verification.','','## Working title','','Conservative Target-Speaker Activity Gating for In-Vehicle Speech Recognition under Competing Speech','','## Study status','',
        'The study is an adaptive internal validation using official AISHELL-5 Dev. Earlier stages inspected both internal evaluation pairs. The current stage freezes all model fitting and selection on development sessions. Independent external confirmation is pending.',
        '', '## Methods draft','',
        'Eighteen in-vehicle sessions cover six speaker identities in three pairs. Two identities supply development data. The other four identities form two internal evaluation subsets. Fit sessions 001, 011 and 018 and calibration sessions 002, 012 and 013 remain disjoint. Registration uses a reserved initial region and six seconds of solo speech. Short, cross-session, noisy and wrong-participant registrations test sensitivity.',
        '', 'The pipeline combines a frozen enrollment-conditioned WeSep extractor, ECAPA similarity verification and Qwen3-ASR-0.6B. A 16-unit activity MLP uses twelve observable audio and enrollment features. Three seeds train separately with stronger regularization and an expanded iteration budget. A logistic window classifier pools observable activity probabilities. All trainable parameters are fitted on development-fit sessions.',
        '', 'The conservative router starts from the verified extraction. It suppresses sustained low-probability runs with weak raw and extracted target similarity, available extracted embeddings and a minimum duration of one second. A 100 ms margin at both edges protects neighboring activity. Every output sample equals either its parent sample or zero. Whole-window and exact-zero guards can bypass ASR. Calibration ASR selects thresholds subject to a corpus-CER preservation constraint.',
        '', 'Quality comparisons use fixed hypotheses for byte-identical float32 waveforms after model and engine compatibility checks. Changed waveforms use fresh inference in canonical batches. The exact-zero comparator separates deterministic silence protection from learned gating. Corpus CER and substitution, deletion and insertion counts use target-only references. Target-absent controls use nonempty-output rates and characters per minute.',
        '', 'Three training seeds quantify model sensitivity. Five bootstrap seeds quantify Monte Carlo sensitivity of session-clustered paired CER intervals. Twelve evaluation sessions belong to two speaker pairs, which limits identity-level inference. Batch-one timing includes disk read, uncached feature extraction, extraction, routing and ASR, with registration preparation recorded separately.',
        '', '## Measured results','',
        'All fits met their fixed stopping conditions and the training-seed CER spread was small. The predeclared efficacy screen remains unmet. The primary session-bootstrap interval includes zero and the primary seed improves only one internal speaker pair. For the trained routers, the observed reduction in absent nonempty output is fully reproduced by exact-zero protection.',
        f"The original verified-extraction CER is {pct(get('wesep_verify')['cer'])}. Adding exact-zero protection gives {pct(get('wesep_verify_zero_guard')['cer'])}. The three conservative-router seeds have mean CER {pct(d['mean_cer'])}, sample standard deviation {100*d['sample_sd_cer']:.3f} percentage points and range {100*d['cer_range']:.3f} percentage points.",
        '', f"An exploratory deterministic cosine-run comparator reached CER {pct(simple['cer'])}, with internal-pair CER {pct(get('cosine_run_zero_guard',part='internal_eval1')['cer'])} and {pct(get('cosine_run_zero_guard',part='internal_eval2')['cer'])}. Its CER difference from the original baseline was {100*sr['difference']:+.3f} percentage points with a session-bootstrap interval [{100*sr['ci95'][0]:+.3f}, {100*sr['ci95'][1]:+.3f}]. This comparator was added after the main results. Fresh independent confirmation remains pending.",
        '', 'The deterministic comparator reduced full-window insertions by 702 while increasing deletions by 233. Additional deletion on short and low-energy speech remains an important tradeoff. Its mean target-only energy retention relative to the identical-gain verified parent was 0.9658 over 143 valid windows, and mean competitor-only retention was 0.6419 over 130 valid windows.',
        '', 'The development objective selected segment threshold 0.3 and window threshold 0 for every seed. The combined and segment-only routes are consequently identical. The selected window-only ablation reduces to exact-zero protection. This documents a rejected component within the selected pipeline.',
        '', 'Use the linked result tables for all per-pair counts, target-absence behavior, registration controls, failure strata, uncertainty and runtime. Preserve negative findings and the zero-guard attribution when drafting the final abstract.',
        '', '## Evidence-linked tables','',
        '- summary.csv contains corpus CER, S/D/I and both internal pairs for three seeds and ablations.',
        '- zero_guard_summary.csv and learning_vs_zero_guard.json isolate the contribution of learned masking.',
        '- matched_registration.csv contains matched-subset registration sensitivity.',
        '- failure_strata.csv and sir_overlap_strata.csv contain diagnostic strata with sample counts.',
        '- paired_bootstrap.json, training_seed_sensitivity.csv and retraining_check.json separate uncertainty sources.',
        '- end_to_end_timing.csv contains paired-workload P50/P95, RTF and memory.',
        '', '## Discussion and remaining evidence','',
        'The original restoration router reduced deletion while increasing competing-speaker insertion. Conservative suppression tests the complementary tradeoff. Low-energy target speech, short utterances and overlap boundaries are prespecified diagnostic conditions. A stable training process and a statistically supported transferable ASR gain are separate evidence questions.',
        '', 'The current dataset has two training identities, four internal evaluation identities and one extraction architecture. Wrong registration uses the other present participant. An unrelated absent enrollment identity remains a useful control. Nearfield SI-SDR, SDR and segmental SNR require delay and channel validation. Physical suppression comparisons should preserve gain. Fresh independent identities, a second extractor, a broader acoustic setting and a clearly supported methodological contribution remain priorities before final submission.',
        '', '## Writing work that can proceed','',
        'Prepare the dataset protocol, reproducibility statement, implementation description, measured failure analysis and tables. Verify current journal instructions, complete related-work references and establish the contribution against closely related target-speaker detection, extraction and selective ASR studies before finalizing a submission claim. No external submission has been made.']
    (ROOT/'docs/MANUSCRIPT_EVIDENCE.md').write_text('\n'.join(draft)+'\n',encoding='utf8')
    figure(public,d)
    summary_rows=read_csv(public/'summary.csv')+read_csv(public/'zero_guard_summary.csv')+read_csv(public/'simple_control'/'summary.csv')
    summary_rows += [r for r in prior if r['method'] in ('valid_simple_gate','calibrated_window','gain_target_vad','segment_mlp','segment_router')]
    write_csv_local(public/'experiment_master_table.csv',summary_rows)
    print('WRITEUP COMPLETE',flush=True)


def write_csv_local(path,rows):
    columns=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',encoding='utf8',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=columns);writer.writeheader();writer.writerows(rows)


def figure(public,d):
    simple=next(r for r in read_csv(public/'simple_control/summary.csv') if r['partition']=='evaluation' and r['registration']=='same_session' and r['kind']=='conversation')
    bars=[('wesep_verify',d['baseline']['cer']),('cosine rule',float(simple['cer']))]+[('seed '+str(r['seed']),r['cer']) for r in d['seed_results']]
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="900" height="440" viewBox="0 0 900 440">',
        '<rect width="900" height="440" fill="#f7f8fa"/><text x="44" y="42" font-family="sans-serif" font-size="24" fill="#172033">Stage 3 internal evaluation CER</text>',
        '<text x="44" y="70" font-family="sans-serif" font-size="14" fill="#506079">192 target conversation tasks · three training seeds · lower CER is better</text>']
    for i,(name,value) in enumerate(bars):
        y=110+i*60;w=value*650
        svg.append(f'<text x="44" y="{y+22}" font-family="sans-serif" font-size="16" fill="#172033">{html.escape(name)}</text><rect x="220" y="{y}" width="{w:.1f}" height="32" rx="4" fill="{"#607080" if i==0 else "#247b92"}"/><text x="{230+w:.1f}" y="{y+22}" font-family="sans-serif" font-size="17" fill="#172033">{100*value:.2f}%</text>')
    svg.append('<text x="44" y="425" font-family="sans-serif" font-size="13" fill="#506079">Adaptive internal validation on two previously inspected speaker pairs. External confirmation pending.</text></svg>')
    (public/'cer_comparison.svg').write_text(''.join(svg),encoding='utf8')

if __name__=='__main__':main()
