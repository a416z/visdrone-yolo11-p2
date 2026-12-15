# 六组配对实验数据 · 2026-12-15

[项目首页](../../README.md) · [训练与评测分析](../../docs/seed1.md) · [实验设计](../../docs/integrated-training-evaluation.md)

A1 为 YOLO11n，B1 为标准 P2，C1 为轻量 P2。D1 从 A1 继续微调，E1 与 F1 从同一 C1 分别保留和裁去 P5。每组使用本阶段末轮权重。所有文件均可单独下载。

## 数据字典

| 文件 | 内容与单位 |
| --- | --- |
| [protocol.json](protocol.json) | 训练与评测环境、实际配方、父子关系、末轮权重 SHA-256、评分范围和计时边界。移除本机路径，保留源文件名和摘要 |
| [training-checks.json](training-checks.json) | B1–F1 队列状态与校验文件数、六组 last / best 权重、64 批抽查和 F1 裁剪误差 |
| [training.csv](training.csv) · [epochs.csv](epochs.csv) | 本阶段训练总表用百分数，逐轮训练器指标用 0–1，时间为秒。微调从第 1 轮重新计数 |
| [loss-val.json](loss-val.json) | 独立的 A1 损失函数对照，仅使用 val。small_hits 和 crowded_hits 的顺序由 small_hit_columns 指定 |
| [accuracy-500.csv](accuracy-500.csv) · [classes-500.csv](classes-500.csv) | 两个划分、六组末轮权重、十类明细。AP、AR、命中率和触顶率用 0–1，空值表示无有效样本 |
| [hits-500.csv](hits-500.csv) | 逐图有效小目标数与六组各自命中数。按 gt_small 过滤拥挤图后，先合计命中数和目标数再相除 |
| [predictions.json](predictions.json) | 逐组图像数、原始预测归档摘要、忽略区处理前达到 500 / 1,000 框的张数。D1、F1 额外核对实现间一致性 |
| [contrasts_pp.csv](contrasts_pp.csv) | 两划分各七对差值，候选减参照，单位为百分点 |
| [resources.json](resources.json) | 未融合参数量、THOP GFLOPs、权重字节数、输出位置数和 16 张图的单模型推理峰值显存 MiB |
| [timing-ms.csv](timing-ms.csv) · [rounds.json](rounds.json) | 每轮每图十条路径的毫秒数、每轮统计、输出差异与 GPU 状态采样 |
| [latency.csv](latency.csv) | 各统计量分别取三轮中位数。mean 和 P50 / P95 / P99 单位为 ms，fps 为各轮 1,000 / 平均毫秒数再取中位数 |
| [acceptance.json](acceptance.json) | 主表验收、同轮 P95 降幅（%）、test-dev 未舍入差值（百分点） |

实现后缀第一位控制锁页输入缓冲，第二位控制预筛后处理。00 为原版，11 同时启用。数据索引摘要对排序后的每行 `图像名<TAB>图像字节数<TAB>标注内容 SHA-256<LF>` 按 UTF-8 计算，未对图像内容逐字节哈希。

## 离线复核

在仓库根目录执行。第一条命令仅使用 Python 标准库。第二条命令重绘报告插图，需 Matplotlib 3.8+ 和微软雅黑、Noto Sans CJK SC、PingFang SC 或思源黑体之一。

```bash
python tools/verify_seed1.py
python tools/plot_seed1.py
```

复核范围包括轮次与父权重指纹、按类宏平均、拥挤命中率、七组差值、逐图延迟分位数和验收条件。原始图像、预测数组、六份权重及服务器训练环境未随仓库分发。复核使用归档数值，重新推理或重新匹配原始检测框需要另备相应文件。
