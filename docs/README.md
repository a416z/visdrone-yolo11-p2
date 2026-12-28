# 技术文档索引

[项目首页](../README.md) · **[阶段成果展示](milestones.md)** · [实验数据归档](../results/README.md) · [模型权重](https://github.com/a416z/visdrone-yolo11-p2/releases)

## 从检测结构到局部放大

[阶段报告](milestones.md)从一个验证样本出发，说明为什么保留 P2、怎样选出唯一的放大窗口，以及哪些图像的命中数反而减少。[查看选区实例](stage-window.svg) · [比较两档 IoU 下的收益范围](stage-hits.svg)

## 2026-12-24 · Q9 局部放大与跨尺度融合

[全量对照](../docs/q9.md) · [Q3–Q8 诊断](../docs/q3-q8.md) · [推理代码](../experiments/q9/) · [评分与复核](../results/q9-val/)

## 检测性能与消融实验

| 实验 | 评估内容 |
| --- | --- |
| **[Q2 正样本分配](q2-assignment.md)** · 2026-12-23 | 对比冻结权重回放与正式验证。两次微调均提高极小目标召回，小目标 AP 变化方向不一致。[逐类图](q2-classes.svg) · [实验代码](../experiments/q2/) · [数据与复核](../results/q2-val/) |
| **[Q1 小目标辅助定位损失](q1-nwd.md)** · 2026-12-22 | 两组配对微调，目标尺度、类别与续训影响。[逐类图](q1-classes.svg) · [数据与复核](../results/q1-val/) |
| [H 混合精度推理](../results/r3-val/) · 2026-12-20 | R1–R3 的精度与配对延迟、双种子连续推理及同场复查。[推理实现](../infer_r3.py) |
| **[主干网络消融与模型选择](backbone-ablation.md)** · 2026-12-17 | H、L、J 六组微调，验证集精度、类别差异与续训记录。[微调曲线](backbone-training.svg) · [数据与复核](../results/backbone-val/) |
| [双随机种子配对分析](paired-study.md) · 2026-12-16 | 13 个训练阶段，等训练预算下的 D、G、H 结构消融，密集场景覆盖率、大目标误检与推理延迟。[数据与离线复核](../results/paired-seeds/) |
| [八组实验与模型选择](p2-study.md) · 2026-12-15 | 新增标准四尺度模型 G1 和标准三尺度模型 H1，比较五种累计训练 120 轮的结构。[配对精度与同场测速](../results/seed1-extended/) |
| [六组配对消融实验](seed1.md) · 2026-12-15 | [训练协议](seed1.md#模型配置与训练协议) · [评估指标](seed1.md#评估指标) · [检测性能](seed1.md#检测性能) · [推理延迟与资源消耗](seed1.md#推理延迟与资源消耗) · [数据字典与离线复核](../results/seed1/README.md) |
| [多随机种子实验设计](integrated-training-evaluation.md) | 训练配置、等训练轮数对照、推理消融与预设判据。[实验计划清单](../configs/integrated-plan.json) |
| [P2–P4 三尺度模型评估](phase-final.md) · 2026-12-14 | 固定模型权重，验证推理输出一致性与延迟分布 |
| [P2–P4 与 C20 分块推理对照](direct-comparison.md) · 2026-12-11 | 两种网络架构分别采用基准实现与联合优化实现，比较检测精度和尾延迟 |
| [五组基准实验与早期架构筛选](optimization-results.md) | 随机种子 0，训练 100 个 epoch。[检测精度与计算量](comparison.png) · [训练曲线](training-curves.png) |

## 网络架构与计算效率

| 主题 | 技术文档 |
| --- | --- |
| 特征融合与检测头设计 | [多尺度检测架构](architecture.md) · [P2 边界框回归分支](architecture.md#p2-回归头) · [P5 分支裁剪](architecture.md#p5-分支裁剪) |
| 空间稀疏推理 | [分块推理流程](optimization-results.md#分块推理流程) · [相关方法与实现](optimization-results.md#论文思想与项目实现) · [预测位置数与计算量](optimization-results.md#筛减与算量实测) |
| 查询头与分块预算 | [查询策略 A–F](query-budget-results.md) · [策略 G–M、C20 单查询与跨图像预算分配](query-budget-followup.md) |
| 运行时性能分析 | [分阶段延迟、分块填充与索引开销](runtime-results.md) · [R32DW 稀疏推理实验](sparse-results.md) |

## 实验复现

[环境配置与推理](quickstart.md) · [数据集准备](data.md) · [复现条件与局限性](reproduction.md) · [v0.2.0 基准模型权重](release-notes-v0.2.0.md) · [v0.1.0 分块推理示例权重](release-notes.md)
