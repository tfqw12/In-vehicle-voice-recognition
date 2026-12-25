# 目标存在性门控实验

## 规则与阈值

门控分数是对应 `target_vad` 任务的目标活动保留时长，单位为秒。开发集只使用同会话注册的完整对话、目标缺席和合成静音任务选择阈值，选择指标为目标存在窗口 F1。评测集直接冻结该阈值。
选定阈值为 **0.10 秒**。门控通过时保留已有 `wesep_verify` 文本，门控拒绝时输出空文本。整个实验复用了已有 ASR 缓存，没有重新运行 GPU 推理。

## 评测汇总

| split | kind | registration | CER | S / D / I | 非空输出率 | 字符/分钟 | 门控通过率 |
|---|---|---|---:|---|---:|---:|---:|
| development | conversation | cross_session | 67.18% | 302 / 391 / 173 | NA | NA | 91.67% |
| development | conversation | noisy_0db | 73.62% | 361 / 326 / 262 | NA | NA | 91.67% |
| development | conversation | same_session | 70.40% | 832 / 1740 / 691 | NA | NA | 87.50% |
| development | conversation | short_1s | 63.15% | 320 / 413 / 81 | NA | NA | 87.50% |
| development | conversation | wrong_speaker | 121.80% | 400 / 704 / 466 | NA | NA | 91.67% |
| development | synthetic_silence | same_session | NA | 0 / 0 / 0 | 0.00% | 0.00 | 0.00% |
| development | target_absent | same_session | NA | 0 / 0 / 79 | 37.50% | 70.08 | 37.50% |
| evaluation | conversation | cross_session | 66.92% | 349 / 708 / 424 | NA | NA | 83.33% |
| evaluation | conversation | noisy_0db | 77.36% | 462 / 765 / 485 | NA | NA | 83.33% |
| evaluation | conversation | same_session | 65.03% | 1568 / 2150 / 1703 | 75.00% | 73.25 | 90.10% |
| evaluation | conversation | short_1s | 77.50% | 361 / 1191 / 163 | NA | NA | 81.25% |
| evaluation | conversation | wrong_speaker | 118.71% | 616 / 1168 / 843 | NA | NA | 83.33% |
| evaluation | synthetic_silence | same_session | NA | 0 / 0 / 0 | 0.00% | 0.00 | 0.00% |
| evaluation | target_absent | same_session | NA | 0 / 0 / 136 | 50.00% | 70.65 | 50.00% |

## 目标存在与目标缺席行为

开发集目标存在召回率为 87.50%，精确率为 90.32%，F1 为 88.89%。评测集目标存在召回率为 90.10%，误接受目标缺席窗口数为 24，目标存在误拒绝窗口数为 19。

## 门控前后关键条件

| split | 条件 | WeSep Verify CER | 门控后 CER | 门控前非空率 | 门控后非空率 | 门控前字符/分钟 | 门控后字符/分钟 |
|---|---|---:|---:|---:|---:|---:|---:|
| development | conversation | 68.35% | 70.40% | NA | NA | NA | NA |
| development | target_absent | NA | NA | 100.00% | 37.50% | 102.90 | 70.08 |
| development | synthetic_silence | NA | NA | 100.00% | 0.00% | 15.00 | 0.00 |
| evaluation | conversation | 64.11% | 65.03% | 100.00% | 75.00% | 80.34 | 73.25 |
| evaluation | target_absent | NA | NA | 100.00% | 50.00% | 94.55 | 70.65 |
| evaluation | synthetic_silence | NA | NA | 100.00% | 0.00% | 15.00 | 0.00 |

## 已知限制

目标活动分数来自现有简单 VAD 保留区间。真实目标缺席窗口仍可能有活动误通过，目标存在窗口也可能因低能量、短话语或边界条件被误拒绝。该实验用于验证规则门控的基础收益，概率校准和学习式存在性模型留待后续。
