# 实验数据归档

[项目首页](../README.md) · [阶段成果展示](../docs/milestones.md) · [文档索引](../docs/README.md) · [复现说明](../docs/reproduction.md)

## 2026-12-24 · Q9 局部放大与跨尺度融合

[548 张逐图命中变化](q9-val/stage-hits.csv) · [选区统计与复核](q9-val/README.md#逐图命中与选区示例) · [全量对照](../docs/q9.md) · [Q3–Q8 诊断](../docs/q3-q8.md) · [推理代码](../experiments/q9/) · [评分与复核](../results/q9-val/)

## 2026-12-23 正样本分配

[Q2 报告](../docs/q2-assignment.md) · [数据字典与复核](q2-val/) · [训练回放](q2-val/replay.csv) · [80 轮日志](q2-val/epochs.csv) · [独立评分](q2-val/val.csv) · [22 项配对差值](q2-val/contrasts.csv)

两个种子各新增一组 H 对照与一组 Q2-C，每组微调 20 轮。按下方实验的累计口径，共完成 **25 个训练阶段、900 轮**。回放、短训、中断后丢弃的批次和续训时重放的数据均不计入轮数。

## 2026-12-22 小目标损失与混合精度推理

- [Q1 训练](q1-val/) · [分析报告](../docs/q1-nwd.md) · [22 项差值](q1-val/contrasts.csv)。在此前 19 个训练阶段的基础上新增两个 20 轮微调，共 21 个阶段、820 轮。
- [R3 推理](r3-val/) · [逐轮延迟](r3-val/timing.csv) · [连续运行记录](r3-val/soak.csv)。复用主干消融中的 H1 和 H2，未增加训练轮数。

## 2026-12-17 主干网络消融

[实验报告](../docs/backbone-ablation.md) · [数据字典与复核](backbone-val/) · [120 轮日志](backbone-val/epochs.csv) · [独立验证集评分](backbone-val/val.csv) · [配对差值](backbone-val/contrasts.csv)

H、L、J 在两个随机种子下各自从 B 独立微调 20 轮。本轮 H 为同机重训的对照，单独归档。合并下方检测尺度实验，两批共完成 19 个训练阶段、780 轮，共用的 B1、B2 主训练只计一次。

## 2026-12-16 双随机种子配对评测

[实验分析](../docs/paired-study.md) · [数据字典与离线复核](paired-seeds/) · [训练记录](paired-seeds/training.csv) · [两套划分的评分](paired-seeds/metrics.csv) · [配对差值](paired-seeds/paired_deltas.csv) · [逐轮计时](paired-seeds/p95.csv)

A、B、D、G、H 覆盖随机种子 1 和 2。C、E、F 仅有种子 1。13 个阶段累计 660 轮，完整训练日志由[首批 360 轮](seed1/epochs.csv)和[新增 300 轮](paired-seeds/epochs-new.csv)组成。

## 2026-12-15 八组扩展评测

[模型选择与分析](../docs/p2-study.md) · [八组精度、五组配对测速及三轮记录](seed1-extended/)

本次增加 G1 和 H1，重新对 D1–H1 计时。下方首批实验的延迟仅在原批次内比较。

## 2026-12-15 检测头消融与推理性能评估

[消融实验报告](../docs/seed1.md) · [数据字典与复核步骤](seed1/README.md) · [360 轮训练日志](seed1/epochs.csv) · [val 与 test-dev 精度](seed1/accuracy-500.csv) · [三轮推理延迟统计](seed1/latency.csv) · [预设判据与结果](seed1/acceptance.json)

A1–F1 使用随机种子 1 和 CIoU + DFL 回归损失。A1、B1、C1 各训练 100 个 epoch。D1 从 A1 初始化，E1 和 F1 从 C1 初始化，分别微调 20 个 epoch。下文的历史基准实验采用不同的模型检查点，独立归档。

## P2–P4 三尺度模型与动态分块的推理优化

[固定权重的推理评估](../docs/phase-final.md) · [配对微调、四种配置的性能对照及 128 张图像的诊断结果](phase-final/evidence.json) · [三尺度模型复测](phase-final/benchmark.json) · [评估结果](phase-final/acceptance.json)

[CUDA 输出一致性预检](followup/2026-12-11/direct-cuda-smoke.json)记录了 24 张验证集图像上的基准实现与联合优化实现的对照结果，覆盖 P2–P4 三尺度模型、C20 单查询和 C20 使用 B10 配额的诊断配置。[实验设计与评估协议](../docs/direct-comparison.md)

## 2026-12-10 后续实验

[实验目录与 SHA-256 校验](followup/2026-12-10/README.md)包含 G–M、C20 单查询、跨图配额校准，以及后处理、输入缓冲与索引复用的跟进数据。

| 分析主题 | 数据 |
| --- | --- |
| 固定分块预算下的排序、候选块替换、阈值选择与跨图像分配 | [查询与配额报告](../docs/query-budget-followup.md) · [K 组预算扫描](followup/2026-12-10/k-budget-sweep.json) · [M1 等预算](followup/2026-12-10/m1-equal-quota.json) · [M2 配额回放](followup/2026-12-10/m2-image-quota.json) |
| 分阶段延迟与单项优化消融 | [执行结果报告](../docs/runtime-results.md) · [M3 分段](followup/2026-12-10/m3-stage-profile.json) · [后处理逐图](followup/2026-12-10/postprocess-timing.json) · [预处理与索引逐图](followup/2026-12-10/preprocess-timing.json) |
| 单查询与跨图像预算策略的评估结果 | [结果总表](followup/2026-12-10/runtime-and-quota-summary.json) · [单查询 test-dev](followup/2026-12-10/single-query-test-dev.json) · [跨图五折](followup/2026-12-10/quota-abstention.json) |

## 基础和历史对照

| 数据 | 评估协议与数据来源 |
| --- | --- |
| 早期方案筛选 | [分辨率、P2 融合宽度、回归头、SPD 和 SAHI 摘要](followup/early-screening.json) · [实验设置与结论](../docs/optimization-results.md#早期方案筛选) |
| 五组基准模型（100 个 epoch） | [对照表](formal/comparison.csv) · [训练协议](formal/protocol.json) · [数据指纹](formal/dataset_manifest.json) · [逐组训练与指标](formal/) |
| PPT 正式权重复查 | [同一权重的本机 test-dev 复测](recheck/PPT_seed0-local.json) |
| R32DW 空间稀疏推理（6 个 epoch） | [逐门限与延迟记录](sparse/) · [试验说明](../docs/sparse-results.md) |
| PPT 上下文融合模型验证集评估，RTX 4070 Laptop | [8×8、16×16 分块推理的精度、延迟与计算量](followup/ppt-sparse-val.json) |
| PPT 四尺度、P2–P4 三尺度模型与 R32DW，RTX 2080 Ti | [20 轮微调与配对 test-dev 对照](followup/paired-heads-test-dev.json) |
| 七种推理配置的 test-dev 基准测试，RTX 2080 Ti | [精度、延迟、掩码与权重指纹](followup/unified-test-dev.json) |
| P2 分块稀疏推理的预测位置统计 | [各尺度、分配置均值与整套数据累计值](followup/p2-position-counts.json) |
| A–F 查询预算与执行实测 | [固定逐图预算、实际分块、离线换块、补齐与索引复测、B10 服务器同场数据](followup/query-budget-summary.json) |
| 四尺度与三尺度模型的重复微调及检测数量上限分析 | [末轮摘要、逐张量核验、逐次延迟及精度](followup/paired-heads-recheck.json) · [实验协议](../docs/optimization-results.md#候选框上限与复训核验) |
| 权重与环境验证 | [权重目录](weights.json) · [正式权重校验](formal-weight-validation.json) · [入口检查](validation.json) · [独立环境审计](repository-audit.json) |

五组基准模型、六轮分块实验和后续研究各自使用独立的评估协议。JSON 记录保留测量值和权重摘要，路径统一为数据集名称。RTX 2080 Ti 的配对测试和七种配置的基准测试分两次独立执行，延迟差值仅在同一测试内比较。 [实验说明](../docs/optimization-results.md)
