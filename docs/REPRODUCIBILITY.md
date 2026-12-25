# 复现说明

## 环境

- Python 3.12
- PyTorch 2.8.0 + CUDA 12.6
- RTX 4060 Ti 8 GB 已完成当前推理基线
- Linux 或 WSL
- 依赖闭包见 `requirements-benchmark-lock.txt`
- 当前本地安装完整性检查结果见 `research/target_benchmark_clean_dependencies.log`

## 数据

将获得许可的 AISHELL-5 Dev 压缩包放到项目根目录，命名为 `Dev.tar.gz`。脚本会计算完整归档 SHA-256。数据文件不进入发布快照。

```bash
PYTHON=.runtime/target-benchmark-env/bin/python
$PYTHON -m scripts.target_benchmark.assets --download
$PYTHON -m scripts.target_benchmark.prepare
$PYTHON -m scripts.target_benchmark.audit --check-archive
```

## 基线

```bash
$PYTHON -m scripts.target_benchmark.frontends
$PYTHON -m scripts.target_benchmark.run --batch-size 4
$PYTHON -m scripts.target_benchmark.analyze
$PYTHON -m scripts.target_benchmark.timing --items 12
```

前端与 ASR 结果支持缓存。相同配置下可从中断位置继续运行。所有结果目录均由配置文件控制。

## 公开结果

发布目录仅包含代码、配置、测试、文档以及不含自然语音文本的汇总指标。原始音频、近场录音、自然对话参考、识别文本、embedding、权重和缓存留在本地评测目录。

## 结果解释

主评测集由四位说话人构成，来自两对独立交谈者。说话人数量有限，报告同时提供按会话和按说话人对的配对 bootstrap。该结果适合作为可复现基线和失败分析起点。

门控阈值只在开发集选择。评测集只使用冻结阈值。注册变化实验只使用每会话前两个长窗口。

## Stage-1 分析复现

已有 `results/local/target_speaker_v1/tasks.json` 和 `predictions.json` 时，CPU 分析可直接执行。

```bash
python scripts/target_benchmark/stage1_analysis.py
```

该命令写入独立 Eval1/Eval2 清单、冻结阈值协议、音频质量表、SIR/重叠分层表、5 个随机种子 bootstrap 表、P50/P95 延迟显存表，以及全窗口、片段掩码和不确定回退路由结果。

时间扩展需要使用项目虚拟环境中的正确 Transformers 版本，并在本机 CUDA 环境中执行。

```bash
.venv/Scripts/python.exe scripts/target_benchmark/time_extension.py --batch-size 4
```

0 ms 版本复用已有 `target_vad` 预测。100、200、300 ms 版本重新生成目标 VAD 掩码并运行 ASR。新增中间文件和预测位于忽略的 `results/local/target_speaker_v1/stage1_extension/`。


## 第二阶段本机实验

协议见 [STAGE2_PROTOCOL.md](STAGE2_PROTOCOL.md)，方法更正见 [STAGE2_CORRECTIONS.md](STAGE2_CORRECTIONS.md)。使用已有 Linux/WSL 推理环境和本地数据资产执行完整流程。

```bash
PYTHON=python bash scripts/run_target_stage2.sh
```

轻量模型在 CPU 上拟合。WeSep/ECAPA 与 Qwen ASR 使用单卡推理，重用已有特征和精确波形缓存。完整流程包含三个训练 seed 的概率对照、五个 bootstrap seed、真实路由 ASR、注册配对分析、VAD 增益诊断、batch 1 端到端计时和发布扫描。

公开结果位于 results/public/target_speaker_v1/stage2。模型、embedding、音频、参考与转写继续保存在忽略的 local 目录。冻结模型哈希、数据签名、缓存审计及复核重训差异均有记录。

## 第四阶段规则保护与软衰减

在前三阶段数据、特征和冻结转写完成后，使用同一 Linux/WSL 推理环境执行下列流程。

```bash
PYTHON=python bash scripts/run_target_stage4.sh
```

主阶段先在三个开发校准会话上评估十二组候选，固定主方案和性能次方案，再执行内部评测、端到端计时及诊断。后续六组软衰减实验显式记录提出时间、开发筛选与失败结果。没有新增软方案通过筛选，内部评测只复现冻结的硬门控对照。

公开产物新增短语音与低能量删除率 bootstrap、恢复与抑制片段的目标／竞争者活动归因、同增益能量汇总、总表、配对计时和显存表。每个原规则任务的区间与转写均与第三阶段精确复核。


## 第五阶段局部恢复与原始音频回退

```bash
PYTHON=python bash scripts/run_target_stage5.sh
```

依赖已有基准、Stage 2 帧特征、Stage 3 与 Stage 4 冻结对照。完整顺序包括四轮开发筛选、每轮冻结内部评测、真实端到端计时、层级失败定位、VAD 覆盖诊断、统计与发布校验。

各轮历史和参数见 [STAGE5_PROTOCOL.md](STAGE5_PROTOCOL.md)。未通过开发筛选的组只复现已有对照。每个开发选中新规则单独评测，全部结果保留。第四组增加短语音和低能量 S+D 约束，以及标注区间的实际波形恢复检查。模型和数据的本地输入哈希保持逐字节校验，公开清单的源代码与文本产物统一按 LF 计算哈希。

质量识别使用批量四和精确波形缓存。运行成本单独使用批量一、十二个会话配对测量。计时生成的转写与质量评测缓存分别管理。
