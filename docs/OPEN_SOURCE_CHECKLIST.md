# 开源检查清单

## 已完成

- [x] 根目录许可证
- [x] `CITATION.cff`
- [x] 上游组件和数据来源说明
- [x] 固定模型 revision、源码 commit 和权重哈希
- [x] 数据归档哈希和来源记录
- [x] 说话人隔离划分
- [x] 评分规范、阈值选择和计时规范
- [x] CPU 单元测试与 GitHub Actions 工作流
- [x] 发布快照白名单与隐私扫描
- [x] 忽略模型、数据、音频、转写和本地缓存

## 提交前再次检查

```bash
git status --short
git ls-files | grep -E '(^|/)(Dev\.tar\.gz|.*\.(wav|mp3|flac|pt|safetensors|npz|TextGrid))$'
python -m scripts.target_benchmark.release
```

第二条命令应无输出。若使用 Windows PowerShell，可用 `git ls-files` 后人工检查路径和后缀。

## 许可审查

代码许可证、数据许可证、预训练模型许可证和上游源码许可证分开处理。数据只提供获取说明与哈希，不将受限录音随代码发布。

发布结果保留无文本的统计表。自然对话文本和识别输出留在本地审阅目录，便于隐私审查。

## 论文复现归档

正式投稿时另行保存完整实验归档，包括原始配置、模型哈希、数据清单、运行日志、逐项评分和硬件信息。公开仓库只放适合公开发布的内容。
