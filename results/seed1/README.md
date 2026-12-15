# 配对消融实验数据 · VisDrone2019-DET · 随机种子 1

[项目首页](../../README.md) · [消融实验报告](../../docs/seed1.md) · [实验设计](../../docs/integrated-training-evaluation.md) · [评估指标定义](../../docs/seed1.md#评估指标)

A1 为 YOLO11n 基线，B1 为标准 P2 四尺度模型，C1 为采用 PPT 回归分支的四尺度模型。D1 从 A1 初始化，E1 与 F1 从 C1 初始化。F1 在微调前移除 P5 预测分支。所有模型使用各阶段的末轮检查点。

## 指标与字段映射

| 报告指标 | CSV 字段 | 统计定义 |
| --- | --- | --- |
| AP、AP<sub>50</sub>、AP<sub>75</sub> | `AP_all`、`AP50_all`、`AP75_all` | 整体平均精度及特定 IoU 阈值下的平均精度 |
| AP<sub>tiny</sub>、AP<sub>S</sub>、AP<sub>M</sub>、AP<sub>L</sub> | `AP_tiny`、`AP_S`、`AP_M`、`AP_L` | 按原图边界框面积分组。极小目标是小目标的子集 |
| AR@500 | `AR500_all` | 每图最多 500 个检测结果时的平均召回率 |
| 密集场景小目标覆盖率 | `crowded_hit_rate` | 密集场景中至少有一个同类预测框满足 IoU ≥ 0.50 的有效小目标占比，允许一对多覆盖 |
| 检测数达上限比例 | `cap_rate` | 忽略区域过滤前达到每图检测数量上限的图像比例 |
| P50、P95、P99 | `p50`、`p95`、`p99` | 单帧延迟的第 50、95、99 百分位数，单位为 ms |

## 数据文件

| 文件 | 内容与单位 |
| --- | --- |
| [protocol.json](protocol.json) | 训练与评估环境、超参数、检查点继承关系、末轮权重 SHA-256、指标定义及计时范围 |
| [training-checks.json](training-checks.json) | B1–F1 任务队列状态与文件校验数量、各模型的末轮与最优检查点摘要、数据增强一致性抽查及 F1 裁剪误差 |
| [training.csv](training.csv) · [epochs.csv](epochs.csv) | 训练汇总表中的检测指标为百分数，逐轮日志中的精确率、召回率和 mAP 使用 0–1 标度。耗时单位为秒。微调阶段的 epoch 从 1 重新计数 |
| [loss-val.json](loss-val.json) | 验证集上的 CIoU 与 NWD 对照。数组 `small_hits` 和 `crowded_hits` 的列顺序由 `small_hit_columns` 定义 |
| [accuracy-500.csv](accuracy-500.csv) · [classes-500.csv](classes-500.csv) | val 和 test-dev 上的模型级宏平均及分类别指标。精度、召回率及各项比例采用 0–1 标度，空值表示该类别和尺度下无有效样本 |
| [hits-500.csv](hits-500.csv) | `gt_small` 为每图有效小目标数，A1–F1 为各模型对应的覆盖数。按 `gt_small` 选出密集场景后，以覆盖数之和除以有效小目标数之和 |
| [predictions.json](predictions.json) | 图像数、预测数组摘要、达到 500 或 1,000 个检测结果上限的图像数。D1 和 F1 额外记录推理实现间的输出差异 |
| [contrasts_pp.csv](contrasts_pp.csv) | 每个数据划分各七组配对差值，按实验组减对照组计算，单位为百分点（pp） |
| [resources.json](resources.json) | 融合前的参数量、单次前向计算量（GFLOPs）、权重字节数、预测位置数及 16 张预检图像上的单模型峰值显存（MiB） |
| [timing-ms.csv](timing-ms.csv) · [rounds.json](rounds.json) | 十种推理配置的逐图延迟（ms）、各轮汇总统计、输出差异与 GPU 状态采样 |
| [latency.csv](latency.csv) | 逐项计算三轮统计量的中位数。`mean` 和各分位数单位为 ms。`fps` 由每轮 1,000 除以该轮平均延迟后取中位数 |
| [acceptance.json](acceptance.json) | 各项判据的评估结果、同轮 P95 相对降幅（%）、test-dev 未舍入差值（pp） |

**推理配置编码。** 模型编号后的第一位表示锁页内存输入缓冲区复用，第二位表示 NMS 前候选框预筛选。0 和 1 分别表示关闭和启用。例如 `F1_00` 为 F1 基准实现，`F1_11` 为 F1 联合优化实现。

**数据索引校验。** 按图像名排序，以 UTF-8 编码依次拼接 `图像名<TAB>图像字节数<TAB>标注内容 SHA-256<LF>` 后计算 SHA-256。图像内容仅以文件大小参与索引校验。

## 离线复核

在仓库根目录执行。第一条命令仅使用 Python 标准库。第二条命令重绘报告插图，需 Matplotlib 3.8+ 和微软雅黑、Noto Sans CJK SC、PingFang SC 或思源黑体之一。

```bash
python tools/verify_seed1.py
python tools/plot_seed1.py
```

脚本检查训练轮次及初始化检查点摘要，并由分类别结果、逐图覆盖数和计时记录复算宏平均、密集场景覆盖率、配对差值、延迟分位数及各项判据。重新执行推理或从原始预测结果计算 AP 需另备数据集、检查点或预测数组。
