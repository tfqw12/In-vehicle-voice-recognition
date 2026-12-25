"""Score all tasks and attribute S/D changes to annotated target utterances."""
from __future__ import annotations
import argparse
from collections import Counter,defaultdict
import csv
from pathlib import Path
import sys
import numpy as np
import soundfile as sf

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.evaluate import POLICY,edit_counts
from scripts.target_benchmark.protocol import (canonical,dump_json,edit_alignment,fingerprint,
    intersection_seconds,load_json,percentile)


def write_csv(path,rows):
    if not rows:return
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf-8',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def metrics(rows):
    counts={key:sum(x[key] for x in rows) for key in ('errors','substitutions','deletions','insertions','reference_units')}
    counts.update(n=len(rows),audio_seconds=sum(x['duration'] for x in rows),
                  reference_empty=sum(x['reference_units']==0 for x in rows),
                  token_cap_hits=sum(x.get('token_cap_hit',False) for x in rows))
    counts['cer']=counts['errors']/counts['reference_units'] if counts['reference_units'] else None
    empty=[x for x in rows if x['reference_units']==0]
    counts['empty_ref_nonempty_output_rate']=sum(x['hypothesis_units']>0 for x in empty)/len(empty) if empty else None
    empty_seconds=sum(x['duration'] for x in empty)
    counts['empty_ref_characters_per_minute']=sum(x['hypothesis_units'] for x in empty)*60/empty_seconds if empty_seconds else None
    by_speaker=defaultdict(list)
    for row in rows:by_speaker[row['speaker']].append(row)
    macro=[]
    for values in by_speaker.values():
        denominator=sum(x['reference_units'] for x in values)
        if denominator:macro.append(sum(x['errors'] for x in values)/denominator)
    counts['macro_speaker_cer']=float(np.mean(macro)) if macro else None
    return counts


def paired_bootstrap(baseline,candidate,cluster,replicates=2000,seed=42):
    """Paired corpus-CER difference, resampling whole clusters with replacement."""
    baseline={x['source_id']:x for x in baseline}
    candidate={x['source_id']:x for x in candidate}
    if set(baseline)!=set(candidate):raise ValueError('Paired comparison IDs differ')
    groups=defaultdict(list)
    for key,row in baseline.items():
        other=candidate[key]
        if row['reference_units']!=other['reference_units']:raise ValueError('Paired references differ')
        groups[row[cluster]].append((row['errors'],other['errors'],row['reference_units']))
    values=np.asarray([np.sum(rows,axis=0) for rows in groups.values()],dtype=np.float64)
    if not len(values) or not values[:,2].sum():return {'clusters':len(values),'difference':None,'ci95':None}
    point=(values[:,1].sum()-values[:,0].sum())/values[:,2].sum()
    if len(values)<2:return {'clusters':len(values),'difference':float(point),'ci95':None}
    rng=np.random.default_rng(seed)
    selected=rng.integers(0,len(values),size=(replicates,len(values)))
    sums=values[selected].sum(axis=1)
    valid=sums[:,2]>0
    diffs=(sums[valid,1]-sums[valid,0])/sums[valid,2]
    return {'clusters':len(values),'difference':float(point),'ci95':[float(x) for x in np.percentile(diffs,[2.5,97.5])],
            'replicates':replicates,'unit':cluster,'direction':'candidate minus raw, negative is improvement'}


def utterance_features(example):
    near,rate=sf.read(ROOT/example['nearfield'],dtype='float32')
    enrolled=sf.read(ROOT/example['enrollment']['audio'],dtype='float32')[0]
    enroll_power=float(np.mean(enrolled.astype(np.float64)**2))
    others=[(x['start'],x['end']) for x in example['intervals'] if x['speaker']!=example['target_speaker']]
    boundaries=[t for span in others for t in span]
    target=sorted([x for x in example['intervals'] if x['speaker']==example['target_speaker']],key=lambda x:x['start'])
    result=[];position=0
    for i,row in enumerate(target):
        chars=len(canonical(row['text']));a,b=row['start'],row['end']
        wave=near[max(0,round(a*rate)):min(len(near),round(b*rate))].astype(np.float64)
        power=float(np.mean(wave**2)) if len(wave) else 0.
        relative_db=10*np.log10(max(power,1e-15)/max(enroll_power,1e-15))
        boundary=any(abs(t-edge)<=.3 for t in boundaries for edge in (a,b))
        result.append({'utterance_id':f"{example['id']}_u{i:03d}",'source_id':example['id'],'session':example['session'],
                       'speaker':example['target_speaker'],'split':example['split'],'start':a,'end':b,'duration':b-a,
                       'characters':chars,'char_start':position,'char_end':position+chars,
                       'nearfield_rms_dbfs':float(10*np.log10(max(power,1e-15))),
                       'relative_to_enrollment_db':float(relative_db),'short_le_1s':b-a<=1.,
                       'short_le_2s':b-a<=2.,'overlap_fraction':intersection_seconds(others,a,b)/max(b-a,1e-9),
                       'boundary_within_300ms':boundary,
                       'competitor_transition_inside':any(a<t<b for t in boundaries)})
        position+=chars
    if position!=len(canonical(example['reference'])):raise ValueError('Utterance reference concatenation differs')
    return result


def attribute_sd(example,prediction,features):
    counts=[{'substitutions':0,'deletions':0} for _ in features]
    lookup={j:i for i,row in enumerate(features) for j in range(row['char_start'],row['char_end'])}
    for operation,i,_ in edit_alignment(example['reference'],prediction):
        if operation not in ('substitution','deletion'):continue
        counts[lookup[i]][operation+'s']+=1
    return [{**row,**count} for row,count in zip(features,counts)]


def retained_fraction(intervals,regions):
    denominator=sum(b-a for a,b in regions)
    if not denominator:return None
    return sum(intersection_seconds(intervals,a,b) for a,b in regions)/denominator


def analyze(config):
    data=ROOT/config['data_dir'];out=ROOT/config['results_dir'];public=ROOT/config['public_dir']
    examples={x['id']:x for x in load_json(data/'examples.json')}
    predictions=load_json(out/'predictions.json')
    tasks=load_json(out/'tasks.json')
    if {x['id'] for x in predictions}!={x['id'] for x in tasks}:raise ValueError('Quality results are incomplete')
    inventory=load_json(data/'inventory.json')
    pair_by_session={x['session']:'+'.join(x['speakers']) for x in inventory['sessions']}
    scored=[]
    for prediction in predictions:
        example=examples[prediction['source_id']]
        row={k:prediction[k] for k in ('id','source_id','method','registration','split','session','speaker','kind','duration','token_cap_hit')}
        row.update(edit_counts(canonical(prediction['reference']),canonical(prediction['prediction'])))
        row['hypothesis_units']=len(canonical(prediction['prediction']));row['speaker_pair']=pair_by_session[row['session']]
        target=[(x['start'],x['end']) for x in example['intervals'] if x['speaker']==example['target_speaker']]
        competitor=[(x['start'],x['end']) for x in example['intervals'] if x['speaker']!=example['target_speaker']]
        row['target_activity_retained_fraction']=retained_fraction(prediction['retained_intervals'],target)
        # This describes retained annotated input time. Extraction can alter the content within that time.
        row['competitor_activity_time_retained_fraction']=retained_fraction(prediction['retained_intervals'],competitor)
        if row['registration']=='wrong_speaker':
            alt=edit_counts(canonical(example['competitor_reference']),canonical(prediction['prediction']))
            row['registered_speaker_errors']=alt['errors'];row['registered_speaker_reference_units']=alt['reference_units']
        else:row['registered_speaker_errors']=row['registered_speaker_reference_units']=None
        scored.append(row)
    write_csv(public/'per_task_metrics.csv',scored)
    grouped=defaultdict(list)
    for row in scored:grouped[(row['split'],row['kind'],row['registration'],row['method'])].append(row)
    summary=[]
    for (split,kind,registration,method),rows in sorted(grouped.items()):
        value={'split':split,'kind':kind,'registration':registration,'method':method,**metrics(rows)}
        if registration=='wrong_speaker':
            ref=sum(x['registered_speaker_reference_units'] for x in rows)
            value['registered_speaker_cer']=sum(x['registered_speaker_errors'] for x in rows)/ref if ref else None
        else:value['registered_speaker_cer']=None
        summary.append(value)
    write_csv(public/'summary.csv',summary)
    paired=[]
    for split in ('development','evaluation'):
        baseline=grouped[(split,'conversation','same_session','raw')]
        for method in config['methods']:
            if method=='raw':continue
            candidate=grouped[(split,'conversation','same_session',method)]
            for cluster in ('session','speaker_pair'):
                ci=paired_bootstrap(baseline,candidate,cluster,config['bootstrap_replicates'],config['seed'])
                paired.append({'split':split,'method':method,**ci})
    dump_json(public/'paired_bootstrap.json',paired)
    # All registration comparisons use exactly the same subset of source IDs.
    registration_rows=[]
    for (split,kind,registration,method),rows in sorted(grouped.items()):
        if kind!='conversation' or registration=='same_session':continue
        ids={x['source_id'] for x in rows}
        base=[x for x in grouped[(split,kind,'same_session',method)] if x['source_id'] in ids]
        raw=[x for x in grouped[(split,kind,'same_session','raw')] if x['source_id'] in ids]
        m,b,r=metrics(rows),metrics(base),metrics(raw)
        registration_rows.append({'split':split,'registration':registration,'method':method,'n':len(rows),'reference_units':m['reference_units'],
                                  'cer':m['cer'],'same_session_same_method_cer':b['cer'],'raw_same_subset_cer':r['cer'],
                                  'cer_change_vs_same_method':m['cer']-b['cer'] if m['cer'] is not None and b['cer'] is not None else None,
                                  'substitutions':m['substitutions'],'deletions':m['deletions'],'insertions':m['insertions'],
                                  'registered_speaker_cer':next(x['registered_speaker_cer'] for x in summary if x['split']==split and x['kind']==kind and x['registration']==registration and x['method']==method)})
    write_csv(public/'registration_comparisons.csv',registration_rows)
    feature_by_source={key:utterance_features(ex) for key,ex in examples.items() if ex['kind']=='conversation'}
    development_levels=[x['relative_to_enrollment_db'] for rows in feature_by_source.values() for x in rows if x['split']=='development']
    low_energy_threshold=float(np.percentile(development_levels,25))
    feature_metadata={'relative_energy_low_threshold_db':low_energy_threshold,'threshold_source':'Development utterance Q25',
                      'short_threshold_seconds':1.,'boundary_seconds':.3,'reference_source':'Mapped original nearfield labels',
                      'attribution':'Reference-character edit alignment mapped to complete annotated utterances. No within-utterance error timestamps.',
                      'energy':'Nearfield utterance RMS relative to same-session reserved enrollment RMS. Crosstalk remains possible.'}
    dump_json(public/'failure_analysis_protocol.json',feature_metadata)
    utterance_rows=[]
    for prediction in predictions:
        if prediction['kind']!='conversation' or prediction['registration']!='same_session':continue
        example=examples[prediction['source_id']]
        for row in attribute_sd(example,prediction['prediction'],feature_by_source[example['id']]):
            row.update(method=prediction['method'],low_energy=row['relative_to_enrollment_db']<=low_energy_threshold)
            utterance_rows.append(row)
    write_csv(public/'utterance_metrics.csv',utterance_rows)
    by_method_id={(x['method'],x['utterance_id']):x for x in utterance_rows}
    failure_rows=[]
    for split in ('development','evaluation'):
        for method in [m for m in config['methods'] if m!='raw']:
            for feature in ('low_energy','short_le_1s','short_le_2s','boundary_within_300ms','competitor_transition_inside','any_overlap'):
                for enabled in (False,True):
                    selected=[x for x in utterance_rows if x['split']==split and x['method']==method and
                              (x['overlap_fraction']>0 if feature=='any_overlap' else x[feature])==enabled]
                    chars=sum(x['characters'] for x in selected)
                    base=[by_method_id[('raw',x['utterance_id'])] for x in selected]
                    s=sum(x['substitutions'] for x in selected);d=sum(x['deletions'] for x in selected)
                    bs=sum(x['substitutions'] for x in base);bd=sum(x['deletions'] for x in base)
                    increased=sum(max(0,x['substitutions']+x['deletions']-b['substitutions']-b['deletions']) for x,b in zip(selected,base))
                    failure_rows.append({'split':split,'method':method,'feature':feature,'feature_present':enabled,'utterances':len(selected),
                                         'reference_characters':chars,'substitutions':s,'deletions':d,'raw_substitutions':bs,'raw_deletions':bd,
                                         'delta_sd':s+d-bs-bd,'delta_sd_per_100_chars':100*(s+d-bs-bd)/chars if chars else None,
                                         'positive_utterance_sd_increase':increased})
    write_csv(public/'failure_strata.csv',failure_rows)
    # Local review material intentionally retains texts and stays outside the release tree.
    by_task={x['id']:x for x in predictions}
    review=[]
    for row in scored:
        if row['method']!='wesep' or row['registration']!='same_session' or row['kind']!='conversation':continue
        raw=next(x for x in scored if x['source_id']==row['source_id'] and x['method']=='raw' and x['registration']=='same_session')
        ex=examples[row['source_id']]
        review.append({'source_id':row['source_id'],'split':row['split'],'delta_sd':row['substitutions']+row['deletions']-raw['substitutions']-raw['deletions'],
                       'reference':ex['reference'],'competitor_reference':ex['competitor_reference'],
                       'raw_prediction':by_task[raw['id']]['prediction'],'wesep_prediction':by_task[row['id']]['prediction'],
                       'raw_counts':{k:raw[k] for k in ('substitutions','deletions','insertions')},
                       'wesep_counts':{k:row[k] for k in ('substitutions','deletions','insertions')}})
    review.sort(key=lambda x:x['delta_sd'],reverse=True)
    dump_json(out/'local_error_review.json',review)
    report={'normalization':POLICY,'config_sha256':fingerprint(config),'summaries':summary,'paired_comparisons':paired,
            'failure_protocol':feature_metadata,'registration_comparisons':registration_rows,'tasks':len(scored),
            'scope':'Internal official-Dev evaluation, two independent held-out speaker pairs. Pure synthetic silence is a separate control.'}
    dump_json(public/'report.json',report)
    write_report(public,report,failure_rows)
    return report


def pct(value):return 'NA' if value is None else f'{value*100:.2f}%'


def write_report(public,report,failure_rows):
    lines=['# 目标说话人简单基线实验报告','','## 数据与协议','',
           '数据来自本地 AISHELL-5 Dev。开发集为 6 个会话、2 位说话人，内部评测集为 12 个会话、4 位说话人。',
           '每会话最多选取 8 个完整标注长对话窗口，对两位目标分别评测。注册区间在所有会话中单独保留。',
           '原始近场 TextGrid 合并构造参考。远场标注差异记录见 inventory.json。',
           '本轮覆盖声纹阈值等简单方案。训练、多随机种子、车载词表更新与概率校准留待后续。',
           f"配置指纹为 `{report['config_sha256']}`。",
           '',
           '## 内部评测集长对话','',
           '| 方法 | CER | S / D / I | 说话人宏平均 CER | 样本数 |',
           '|---|---:|---|---:|---:|']
    for row in report['summaries']:
        if row['split']=='evaluation' and row['kind']=='conversation' and row['registration']=='same_session':
            lines.append(f"| {row['method']} | {pct(row['cer'])} | {row['substitutions']} / {row['deletions']} / {row['insertions']} | {pct(row['macro_speaker_cer'])} | {row['n']} |")
    lines+=['','## 目标缺席控制','',
           '> 重要发现：当前 Qwen3-ASR 配置下，真实竞争者独讲控制和合成静音控制的所有方法均产生非空输出。`wesep_verify` 将目标缺席控制的输出量降至 94.55 字符/分钟，但仍需要后续目标存在性门控。','',
           '| 方法 | 真实竞争者独讲时非空输出率 | 每分钟输出字符 | 合成静音非空输出率 |','|---|---:|---:|---:|']
    for method in sorted({x['method'] for x in report['summaries']}):
        rows=[x for x in report['summaries'] if x['split']=='evaluation' and x['registration']=='same_session' and x['method']==method]
        absent=next(x for x in rows if x['kind']=='target_absent');silent=next(x for x in rows if x['kind']=='synthetic_silence')
        lines.append(f"| {method} | {pct(absent['empty_ref_nonempty_output_rate'])} | {absent['empty_ref_characters_per_minute']:.2f} | {pct(silent['empty_ref_nonempty_output_rate'])} |")
    lines+=['','## 替换与删除归因','',
            '按参考字符的确定性编辑对齐，将替换与删除归入完整目标话语。短语音阈值为 1 秒，边界邻近阈值为 300 ms。',
            '低能量阈值来自开发集目标话语相对注册录音 RMS 的第 25 百分位。',
            '这些分层描述话语级关联。精确到音素或字的时间归因需要额外对齐与人工复核。','',
            '| WeSep 分层 | 话语数 | 参考字符 | 相对 raw 的 S+D 增量 / 百字符 |',
            '|---|---:|---:|---:|']
    for row in failure_rows:
        if row['split']=='evaluation' and row['method']=='wesep' and row['feature'] in ('low_energy','short_le_1s','boundary_within_300ms','any_overlap'):
            value='NA' if row['delta_sd_per_100_chars'] is None else f"{row['delta_sd_per_100_chars']:+.2f}"
            lines.append(f"| {row['feature']} = {row['feature_present']} | {row['utterances']} | {row['reference_characters']} | {value} |")
    lines+=['','## 注册条件','',
            '1 秒注册、跨会话注册、0 dB 白噪声注册与错误说话人注册仅作用于预先指定的每会话前两个评测窗口。',
            'registration_comparisons.csv 使用相同样本子集进行配对比较。错误注册同时报告原目标与实际注册说话人的 CER。',
            '同一会话换目标的实验由每个窗口分别注册两位说话人构成。','',
            '## 统计与计时','',
            'paired_bootstrap.json 提供按会话和按说话人对重采样的配对差值。内部评测仅含两对独立说话人，应结合样本规模解释区间。',
            '质量推理按相同波形内容去重，记录批量墙钟时间。端到端计时单独运行，结果见 timing_summary.json。',
            '门控保留比例衡量标注时间覆盖。提取器在保留时间内仍会改变内容，声学抑制效果由识别与错误分析共同评价。','',
            '## 文件','',
            '- summary.csv 和 per_task_metrics.csv 保存汇总与逐任务指标。',
            '- utterance_metrics.csv 和 failure_strata.csv 保存话语级归因与分层。',
            '- registration_comparisons.csv 保存注册条件比较。',
            '- 原始文本、音频、embedding 与人工复核清单保存在本地结果目录。','']
    (public/'report.md').write_text('\n'.join(lines),encoding='utf8')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,default=ROOT/'configs/target_speaker_v1.json')
    args=p.parse_args();report=analyze(load_json(args.config));print('ANALYSIS COMPLETE',report['tasks'])


if __name__=='__main__':main()
