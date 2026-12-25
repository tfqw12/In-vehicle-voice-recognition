# WeSep 目标语音保留损伤分析

## 目的与复现范围

本分析使用已生成的 WeSep 和 `wesep_verify` 任务保留区间，以及既有逐目标话语编辑统计。没有重新运行 GPU 推理。保留比例由标注目标话语时间与任务保留区间的交集计算。
替换和删除沿用公开基准的完整话语级字符对齐。它们用于定位关联分层，无法提供话语内部的错误时间戳。

## 按 `wesep_verify` 保留比例分层

| 分层 | 话语数 | 参考字符 | WeSep S+D/百字符 | WeSep Verify S+D/百字符 | 增量/百字符 | WeSep Verify平均保留 | 完全移除 |
|---|---:|---:|---:|---:|---:|---:|---:|
| development / gt0_le50 | 35 | 595 | 50.42 | 82.02 | +31.60 | 28.70% | 0 |
| development / gt50_le90 | 87 | 1504 | 33.98 | 39.10 | +5.12 | 76.83% | 0 |
| development / gt90 | 92 | 1526 | 22.74 | 25.10 | +2.36 | 96.16% | 0 |
| development / zero | 116 | 1010 | 79.70 | 97.13 | +17.43 | 0.00% | 116 |
| evaluation / gt0_le50 | 31 | 539 | 52.88 | 83.67 | +30.80 | 27.24% | 0 |
| evaluation / gt50_le90 | 172 | 2547 | 30.00 | 36.20 | +6.20 | 77.75% | 0 |
| evaluation / gt90 | 279 | 3992 | 22.62 | 23.85 | +1.23 | 96.12% | 0 |
| evaluation / zero | 159 | 1258 | 77.03 | 97.85 | +20.83 | 0.00% | 159 |

## 失败分层

下表给出 `wesep_verify` 相对 WeSep 的替换加删除变化。

| split | 条件 | 话语数 | 参考字符 | WeSep S+D/百字符 | Verify S+D/百字符 | 增量/百字符 | Verify平均保留 |
|---|---|---:|---:|---:|---:|---:|---:|
| development | low_energy=False | 247 | 4091 | 37.52 | 47.84 | +10.32 | 61.13% |
| development | low_energy=True | 83 | 544 | 78.68 | 88.79 | +10.11 | 17.31% |
| development | short_le_1s=False | 253 | 4457 | 41.13 | 51.33 | +10.21 | 59.67% |
| development | short_le_1s=True | 77 | 178 | 73.03 | 85.39 | +12.36 | 18.68% |
| development | short_le_2s=False | 167 | 3853 | 39.61 | 49.57 | +9.97 | 61.55% |
| development | short_le_2s=True | 163 | 782 | 55.88 | 67.77 | +11.89 | 38.38% |
| development | boundary_within_300ms=False | 218 | 3241 | 39.90 | 51.50 | +11.60 | 51.54% |
| development | boundary_within_300ms=True | 112 | 1394 | 48.06 | 55.31 | +7.25 | 47.30% |
| development | competitor_transition_inside=False | 174 | 1617 | 43.54 | 54.67 | +11.13 | 44.75% |
| development | competitor_transition_inside=True | 156 | 3018 | 41.72 | 51.56 | +9.84 | 56.08% |
| development | any_overlap=False | 113 | 1313 | 40.06 | 50.88 | +10.81 | 47.22% |
| development | any_overlap=True | 217 | 3322 | 43.26 | 53.34 | +10.08 | 51.61% |
| evaluation | low_energy=False | 594 | 8115 | 34.44 | 41.70 | +7.26 | 67.18% |
| evaluation | low_energy=True | 47 | 221 | 57.01 | 77.83 | +20.81 | 24.06% |
| evaluation | short_le_1s=False | 502 | 7988 | 34.30 | 41.66 | +7.36 | 68.33% |
| evaluation | short_le_1s=True | 139 | 348 | 52.01 | 65.52 | +13.51 | 48.45% |
| evaluation | short_le_2s=False | 323 | 6768 | 33.07 | 39.75 | +6.68 | 70.36% |
| evaluation | short_le_2s=True | 318 | 1568 | 43.56 | 55.23 | +11.67 | 57.58% |
| evaluation | boundary_within_300ms=False | 408 | 5756 | 33.25 | 41.63 | +8.37 | 64.31% |
| evaluation | boundary_within_300ms=True | 233 | 2580 | 39.03 | 44.96 | +5.93 | 63.50% |
| evaluation | competitor_transition_inside=False | 367 | 4208 | 34.29 | 42.04 | +7.75 | 62.68% |
| evaluation | competitor_transition_inside=True | 274 | 4128 | 35.80 | 43.29 | +7.49 | 65.80% |
| evaluation | any_overlap=False | 317 | 4014 | 32.98 | 41.16 | +8.17 | 63.54% |
| evaluation | any_overlap=True | 324 | 4322 | 36.95 | 44.05 | +7.10 | 64.49% |

## 解释与限制

低能量、短话语、竞争者边界和重叠分层来自标注近场目标轨道及同会话注册能量。保留比例反映掩码时间覆盖，提取器在保留时间内的波形变化由 S/D 统计体现。
当前分层为描述性配对统计。会话和说话人数量有限，结果适合指导后续方法设计。精确的字级时间归因仍需要额外强制对齐或人工复核。
