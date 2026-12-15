# 文档索引

[项目首页](../README.md) · [六组实测](seed1.md) · [四路对照](direct-comparison.md) · [全部数据](../results/README.md) · [GitHub Releases](https://github.com/a416z/visdrone-yolo11-p2/releases)

| 主题 | 文档 |
| --- | --- |
| **2026-12-15 六组对照** | [训练曲线、十类结果、同轮数比较与推理消融](seed1.md) · [可复算数据](../results/seed1/README.md) |
| 整合训练与评测 | [六组训练、同预算对照、推理消融及验收](integrated-training-evaluation.md) · [任务清单](../configs/integrated-plan.json) |
| 2026-12-14 阶段定版 | [静态三头推理、测试方法与验收标准](phase-final.md) |
| 模型结构与精度 | [P2 接入、轻量回归、静态三头](architecture.md) · [早期筛选、100 轮正式对照与配对复测](optimization-results.md) |
| 空间筛减原理 | [分块推理流程](optimization-results.md#分块推理流程) · [论文与实现](optimization-results.md#论文思想与项目实现) · [位置和算量账目](optimization-results.md#筛减与算量实测) |
| 查询训练与配额 | [A–F 组](query-budget-results.md) · [G–M、C20 单查询与跨图配额](query-budget-followup.md) |
| 实际执行与尾延迟 | [补齐、索引、分段归因与独立 A/B](runtime-results.md) · [两种结构接入合并优化](direct-comparison.md) · [六轮 R32DW 分块试验](sparse-results.md) |
| 使用与复现 | [安装、预测、训练与评估](quickstart.md) · [数据准备](data.md) · [复现与结果边界](reproduction.md) |

五组标准训练的图表见 [精度与计算量](comparison.png) 和 [训练曲线](training-curves.png)。Release 说明见 [v0.2.0 正式权重](release-notes-v0.2.0.md) 和 [v0.1.0 分块演示权重](release-notes.md)。
