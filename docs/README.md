# 文档索引

[项目首页](../README.md) · [结果归档](../results/README.md) · [GitHub Releases](https://github.com/a416z/visdrone-yolo11-p2/releases)

| 想了解什么 | 文档 |
| --- | --- |
| 哪种优化有效，精度和延迟如何变化 | [五组正式训练](optimization-results.md#五组标准训练) · [七条路径统一测速](optimization-results.md#统一测速) |
| P3 如何筛选 P2 区域，三篇论文怎样融入 | [分块推理流程](optimization-results.md#分块推理流程) · [论文与实现对照](optimization-results.md#论文思想与项目实现) |
| 筛掉多少预测位置，算量和尾延迟怎样变化 | [预测位置统计](optimization-results.md#预测位置统计) · [筛减与算量实测](optimization-results.md#筛减与算量实测) |
| A–F 组怎样改善紧预算选块，下一阶段如何验收 | [查询预算阶段结论](query-budget-results.md) · [机器可读阶段数据](../results/followup/query-budget-summary.json) |
| 放宽候选框上限会怎样，复训结果是否独立 | [500 与 1000 框配对复测](optimization-results.md#候选框上限与复训核验) |
| 怎样安装、下载权重、训练和评分 | [使用指南](quickstart.md) |
| 如何准备原始 VisDrone 数据和转换标签 | [数据准备](data.md) |
| P2 怎样接入，回归头如何简化，静态三头裁掉哪些层 | [网络结构](architecture.md) |
| 评分口径、历史环境和复现检查 | [复现与结果边界](reproduction.md) |
| 怎样复核早期空间筛减实验 | [六轮 R32DW 分块试验](sparse-results.md) |

五组标准训练的图表见 [精度与计算量](comparison.png) 和 [训练曲线](training-curves.png)。Release 说明见 [v0.2.0 正式权重](release-notes-v0.2.0.md) 和 [v0.1.0 分块演示权重](release-notes.md)。
