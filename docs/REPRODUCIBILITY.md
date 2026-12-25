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
