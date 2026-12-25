# 三个目标期刊的作者指南访问记录

核验日期为 2026-12-25，优先级沿用用户指定顺序。

| 优先级 | 期刊 | 官方作者指南入口 | 当前核验状态 |
|---|---|---|---|
| 1 | Applied Acoustics | https://www.sciencedirect.com/journal/applied-acoustics/publish/guide-for-authors | 正文待获取 |
| 2 | Digital Signal Processing | https://www.sciencedirect.com/journal/digital-signal-processing/publish/guide-for-authors | 正文待获取 |
| 3 | Speech Communication | https://www.sciencedirect.com/journal/speech-communication/publish/guide-for-authors | 正文待获取 |

## 访问证据与更正

本轮重试了三个 ScienceDirect 标准入口、三个 Elsevier 作者资料 PDF 入口，以及 Digital Signal Processing 和 Speech Communication 的 Elsevier 旧入口。8 次本地 HTTP 请求均返回 403。网页工具多次返回空响应，未提供有效正文。访问日志保存在 `results/public/target_speaker_v1/stage5/journal_access.json`。

进度消息曾提前报告指南读取成功，并给出缺乏有效来源支持的期刊范围和收费信息。该消息及相关具体要求已经撤回。当前文档仅保留访问状态。三个期刊的摘要长度、Highlights、投稿费用、开放获取政策、审稿形式与时长、AI 披露和提交格式均保留为待核验。

## 可先行整理的项目材料

以下为本项目的论文准备工作清单，期刊专属要求将在取得官方正文后逐条映射。

- 明确声学问题、系统输入、注册假设、目标缺席和注册失配条件。
- 固定开发选择与独立确认的角色，并披露此前对内部评测集的多次查看。
- 保留全部候选及负结果，解释删除、替换、插入之间的变化。
- 完整报告短语音、低能量、重叠边界、SIR 和重叠比例诊断。
- 提供真实 ASR 结果、配对统计区间、运行耗时、显存与本机复现命令。
- 准备数据可用性、代码可用性、第三方资源许可、作者贡献和利益冲突材料。
- 继续将原始录音、参考和识别文本、声纹向量、模型权重及缓存留在本地忽略目录。

## 投稿推进判断

新规则首先接受开发集约束检查。通过后再冻结进入适应性内部验证。独立身份和独立环境的确认、声学机制证据及完整运行成本，仍是下一轮论文证据整理的重点。本轮暂未核实期刊分区、录用概率或审稿速度。
