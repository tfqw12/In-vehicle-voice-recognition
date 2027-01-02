# Reproducible In-Car Target-Speaker ASR Baselines

面向单卡消费级 GPU 的车内目标说话人转写基准。当前版本围绕简单方法、失败分析与可复现协议展开，使用 Qwen3-ASR-0.6B、WeSep BSRNN + ECAPA 和 Silero VAD。

## 最新分析与设备迁移

[说话人对验证说明](docs/PAIR_VALIDATION.md) 汇总已完成的 pair-level 统计、12 对新增说话人探索性评测、556 组近场/远场匹配混合、短语音阈值重放和 release 阈值迁移。新增 pair 的同人注册等权 CER 变化为 −2.34 个百分点。原始每个 Eval 集各有 3 对说话人，结果随 pair 和声学条件变化。各队列分别报告。

[设备迁移说明](docs/DEVICE_MIGRATION.md) 区分 GitHub 公开材料与本地私有快照，说明恢复校验、环境重建、TensorRT 引擎重建和论文交接事项。录音、识别文本、声纹、权重与工作论文保存在私有迁移包中。

## Eval1 与 Eval2 配对复核

在原始双人注册队列中，相似度筛选的混合波形回填相对 hard 0.25 的同人注册 CER 变化为 Eval1 −0.55、Eval2 −3.53、合并 −1.94 个百分点。Eval1 的区间跨零。Eval2 中一对说话人贡献了净减少的 308 个字符错误中的 218 个。短于 1 秒的目标片段仅有 93/794 通过筛选。逐段近场对照评估声学包络相关性，字符变化按整窗统计。

[复核方法和证据索引](docs/MAJOR_REVISION_EVIDENCE.md) 说明会话及说话人对重采样、局部声学对照、放行代价和独立扩展队列。[匿名逐任务编辑计数](results/public/target_speaker_v1/stage7/revision/paired_edits.csv) 可用于复算三条路径的 S/D/I、CER 与缺席输出。原始转写、注册特征和逐样本掩码保留在本地。

## 评测内容

- 原始远场音频与通用 VAD。
- 分段声纹余弦阈值门控。
- 2 秒滑窗、0.5 秒步长的目标活动筛选。
- WeSep 目标提取与提取后声纹验证。
- 近场输入和人工目标时间掩码诊断。
- 目标缺席、合成静音、切换目标和四种注册条件。
- 低能量、短话语、重叠与边界相关的替换和删除归因。
- WeSep 与 `wesep_verify` 的目标语音保留损伤分层。
- 基于目标活动时长的简单目标存在性门控。

[实验结果](results/public/target_speaker_v1/report.md) 保存当前基准结果。[保留损伤报告](results/public/target_speaker_v1/retention_damage_report.md) 分析提取后验证造成的目标语音保留变化。[存在性门控报告](results/public/target_speaker_v1/presence_gate_report.md) 给出阈值选择和门控前后对比。[协议说明](docs/BENCHMARK_PROTOCOL.md) 解释划分、参考、阈值和统计口径。[复现说明](docs/REPRODUCIBILITY.md) 提供安装与运行步骤。[开源说明](docs/OPEN_SOURCE_CHECKLIST.md) 记录发布范围。

## 数据协议

完整 AISHELL-5 Dev 共 18 个会话，约 3.93 小时远场录音，来自 6 位说话人。此前使用的 P0247/P0248 所在 6 个会话归入开发集，其余 12 个会话、4 位说话人归入内部评测集。

每会话选取 8 个完整标注长对话窗口，并分别指定两位目标，共 288 个长对话目标样本。另有 72 个真实竞争者独讲控制与 36 个合成静音控制。所有会话单独保留注册区间。

目标参考统一来自映射后的原始近场 TextGrid。远场 TextGrid 的内容差异保存在清点记录中。该划分使用官方 Dev 内部子集，评测说话人覆盖两对独立交谈者。

## 第二阶段与方法更正

旧版 Stage-1 门控曾使用依赖标注的保留比例，原 60.86% CER 已撤回。修正后的简单门控为 65.03%，原 wesep_verify 基线为 64.11%。第二阶段推理采用音频特征与冻结概率，详细结果见 [中文实验解读](results/public/target_speaker_v1/stage2/analysis_zh.md) 和 [完整实验表](results/public/target_speaker_v1/stage2/report.md)。

```bash
python -m scripts.target_benchmark.stage2 all
python -m scripts.target_benchmark.stage2_diagnostics
python -m scripts.target_benchmark.stage2_timing --items 12
```

## 第三阶段与三种子端到端实验

第三阶段补齐了 seed 42、43、44 的完整转写、目标缺席、静音与注册失配评测。三个活动模型分别在 267、302、278 次迭代停止，CER 为 64.01%、64.06%、63.95%，原 wesep_verify 为 64.11%。训练稳定，当前学习路由的 CER 收益较小。

补充探索对照移除学习概率条件，沿用固定余弦上限、持续时长与边界保护。该简单规则在两个内部评测组上达到 70.66% 与 44.68%，合并 CER 为 56.45%。该对照在查看第三阶段主结果后加入，后续将优先验证新身份与独立条件。目标缺席控制及精确静音保护对照单独报告。

本轮使用本机 CPU 与 RTX 4060 Ti 8 GB。详见[第三阶段报告](results/public/target_speaker_v1/stage3/analysis_zh.md)、[完整实验总表](results/public/target_speaker_v1/stage3/experiment_master_table.csv)、[研究协议](docs/STAGE3_PROTOCOL.md)和[论文方法与结果证据稿](docs/MANUSCRIPT_EVIDENCE.md)。

```bash
PYTHON=python bash scripts/run_target_stage3.sh
```

该入口依赖基础基准与 Stage-2 特征已准备完成。新增的 ASR 缓存保护会保留完整批次重放前已有的结果，相同波形在对比实验中共享固定转写。原始录音、文本、声纹和训练头继续保存在本地忽略目录。

## CPU 快速检查

```bash
python -m pip install -r requirements-benchmark-cpu.txt
python -m unittest discover -s tests -p 'test_target_benchmark*.py'
python -m unittest discover -s tests -p 'test_metrics.py'
```

这些检查使用合成测试数据，覆盖评分、注册、划分和门控逻辑。

## GPU 完整复现

推荐 Linux 或 WSL、Python 3.12 和 CUDA 版 PyTorch。当前实验硬件为 RTX 4060 Ti 8 GB。

```bash
bash scripts/setup_target_benchmark.sh
```

从数据提供方取得 AISHELL-5 Dev，将 `Dev.tar.gz` 放在项目根目录。已有本地归档可直接复用。归档哈希见 `results/public/target_speaker_v1/inventory.json`。

```bash
PYTHON=.runtime/target-benchmark-env/bin/python bash scripts/run_target_benchmark.sh
```

源代码和权重下载与数据准备分开。`assets --download` 仅取得固定版本模型和上游源码。推理阶段使用本地模型。质量评测支持内容缓存与中断续跑。Stage-1 分析可以在已有质量缓存基础上重建独立评测清单、冻结协议、音频质量指标、SIR/重叠分层、5 个 bootstrap seed 敏感性和计时显存表。

```bash
python scripts/target_benchmark/stage1_analysis.py
.venv/Scripts/python.exe scripts/target_benchmark/time_extension.py --batch-size 4
```

Stage-1 公开结果包括 `stage1_eval1_manifest.csv`、`stage1_eval2_manifest.csv`、`stage1_frozen_protocol.json`、`stage1_audio_quality.csv`、`stage1_sir_overlap_strata.csv`、`stage1_time_extension_summary.csv`、`stage1_gate_routes.csv`、`stage1_bootstrap_sensitivity.csv`、`stage1_timing_memory.csv` 和 `stage1_report.md`。

## 结果与复现文件

配置保存在 `configs/target_speaker_v1.json`。模型与上游源码哈希保存在 `configs/target_speaker_assets.json`。公开指标位于 `results/public/target_speaker_v1/`。原始录音、参考文本、识别文本、embedding 与缓存位于忽略的本地目录。

质量实验记录批量吞吐，端到端计时使用独立的 batch 1、前端缓存关闭流程。注册 embedding 预先计算，加载与注册准备耗时单独记录。滑窗方法使用离线上下文。

保留损伤和存在性门控实验复用 `results/local/target_speaker_v1/tasks.json`、`predictions.json` 和已有公开逐话语指标，不重新运行 WeSep 或 ASR。可使用以下命令重建新分析文件。

```bash
python scripts/target_benchmark/retention_damage.py
python scripts/target_benchmark/presence_gate.py
```

## 发布范围

`python -m scripts.target_benchmark.release` 生成经过检查的独立发布目录和压缩包。发布目录采用文件白名单，保留代码、配置、文本无关指标、测试和文档。

原有部署与探索记录继续保留在工作区。开源快照聚焦当前目标说话人基准。

第二阶段已加入 CPU 轻量活动模型、目标存在性校准、声纹条件片段路由及三个训练 seed 的概率指标对照。新路由的 ASR 使用固定主 seed 42，统计区间使用五个 bootstrap seed。实验协议见 [STAGE2_PROTOCOL.md](docs/STAGE2_PROTOCOL.md)，方法更正见 [STAGE2_CORRECTIONS.md](docs/STAGE2_CORRECTIONS.md)。车载词表更新、大模型训练和外部语料评测继续列入后续计划。

## 许可与引用

项目原始代码采用 Apache-2.0。数据与上游组件的归属和许可见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。AISHELL-5 Dev 的 OpenSLR 159 目录标注 CC BY-SA 4.0。

软件引用元数据见 `CITATION.cff`。使用基准时也请引用数据集、识别模型与提取模型的原论文。

## 第四阶段持续余弦门控

第四阶段已完成十二组硬门控与保护候选的开发筛选，并在冻结后的内部评测中比较原规则、0.5 秒目标声纹邻域保护和余弦阈值 0.25。主保护方案在开发部分的收益未在内部评测复现。阈值 0.25 的 CER 为 53.31%，原规则为 56.45%，同时总删除从 2115 增至 2341。默认配置继续保持原样。

六组软衰减后续筛选保留完整负结果。短 VAD 岛软衰减恢复部分开发删除，目标缺席非空率从 2/12 升至 3/12，未通过冻结评测筛选。

完整协议见 [STAGE4_PROTOCOL.md](docs/STAGE4_PROTOCOL.md)，结果见 [第四阶段报告](results/public/target_speaker_v1/stage4/report.md) 与 [软衰减报告](results/public/target_speaker_v1/stage4/soft_followup/report.md)。作者指南访问记录见 [APPLIED_ACOUSTICS_CHECK.md](docs/APPLIED_ACOUSTICS_CHECK.md)。

```bash
PYTHON=python bash scripts/run_target_stage4.sh
```


## 第五阶段的删除缓解与层级诊断

新增局部 VAD 岛声纹重算、有限边缘与间隙恢复、原始混合音频回退，以及低 VAD 阈值对照。全部候选先在开发校准会话筛选，再冻结做适应性内部验证。已有方法和默认部署参数保留。

- [实验协议](docs/STAGE5_PROTOCOL.md)
- [结果与研究推进决策](docs/STAGE5_DECISION.md)
- [实验总表](results/public/target_speaker_v1/stage5/experiment_table.csv)
- [三期刊作者指南访问记录](docs/JOURNAL_AUTHOR_GUIDES.md)

已有前三阶段与第四阶段本地依赖时，执行 `PYTHON=python bash scripts/run_target_stage5.sh`。公开结果提供逐任务无文本指标、短语音与低能量 S/D/I、波形恢复归因、目标缺席、注册失配、五种 bootstrap 种子、P50/P95 和显存表。所有语音、文本、声纹与模型缓存继续保存在本地忽略目录。

## Stage 7 P0 独立会话与目标存在性

Stage 7 扩大到官方 AISHELL-5 Eval1 的独立会话，固定前 90 秒、1 秒累计独讲注册、0.5 秒最短注册片段和 100 ms 竞争者边界排除。Eval1 结果见 [Stage 7 报告](results/public/target_speaker_v1/stage7/eval1_report.md)，协议与运行说明见 [STAGE7_P0.md](docs/STAGE7_P0.md)。当前简单存在性门控降低了目标缺席和错误注册的非空输出，同时增加了目标存在窗口的删除，默认方法仍保留为标准原音回退。

## 可控混合与回填区域的源归因

从原始 25 个双人注册会话中筛选带 100 ms 保护区的独讲片段。每对目标源和竞争源来自同一评测集内的不同会话，两边的说话人名单互斥。145 对录音按四档相对声级构成 580 个双源样本，另有 290 个单源对照。

双源样本中有 36 个发生回填，涉及 22 对片段和 13 个目标会话，新增区域累计 9.56 秒。26 个样本由竞争源主导。按新增区域分量能量合计，竞争源占 63.6%，逐一移除目标会话后为 47.7% 至 75.9%。局部 SI-SDR 中位数对目标源为 −8.7 dB，对竞争源为 +9.1 dB。两档强竞争条件分别只有 4 个新增样本，均来自 Eval2。自然远场实验和可控重混实验分别报告。

在 580 个双源样本中，hard 0.25 与 fallback 的整段 CER 分别为 54.14% 和 54.50%。在 36 个发生回填的样本中，两者分别为 29.05% 和 32.86%。保持相同回填位置与增益，单独加回目标源时为 26.90%，单独加回竞争源时为 33.81%。

- [实验设计、结果与复现命令](docs/CONTROLLED_SOURCE_EXPERIMENT.md)
- [全部混合与回填子集的配对比较](results/public/target_speaker_v1/stage7/controlled_source_mixture/controlled_source_paired.csv)
- [逐一移除目标会话的敏感性分析](results/public/target_speaker_v1/stage7/controlled_source_mixture/controlled_source_omissions.csv)
- [可控源实验报告](results/public/target_speaker_v1/stage7/controlled_source_mixture/controlled_source_report.json)
- [可控源汇总指标](results/public/target_speaker_v1/stage7/controlled_source_mixture/controlled_source_summary.csv)
- [可控源逐任务无文本指标](results/public/target_speaker_v1/stage7/controlled_source_mixture/controlled_source_task_metrics.csv)
- [可控源图示](results/public/target_speaker_v1/stage7/controlled_source_mixture/controlled_source_figure.png)
