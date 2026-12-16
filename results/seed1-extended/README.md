# 八组扩展评测数据

[项目首页](../../README.md) · [实验分析](../../docs/p2-study.md) · [指标定义](../../docs/seed1.md#评估指标) · [首批六组归档](../seed1/)

2026-12-15，seed 1。A1–C1 沿用首批评分，D1–F1 重新核对预测，G1、H1 为新增评测。训练采用 CIoU + DFL。所有结果使用各阶段末轮权重。每图最多 500 框，按项目 VisDrone 忽略区域规则过滤后使用 COCOeval。精度评测覆盖 val 548 张和 test-dev 1,610 张。

| 文件 | 内容与单位 |
| --- | --- |
| [accuracy.csv](accuracy.csv) | 八组模型、两套划分的精度，取值 0–1。字段见[数据字典](../seed1/README.md#指标与字段映射) |
| [contrasts_pp.csv](contrasts_pp.csv) | 模型配对差值，左侧减右侧，单位为百分点 |
| [resources.json](resources.json) | 参数量、GFLOPs、权重字节数、16 张预检分配峰值 MiB 和预测位置数 |
| [latency.csv](latency.csv) | D1–H1 的基准和联合优化实现，三轮中位数，延迟为毫秒，FPS 为帧每秒 |
| [rounds.json](rounds.json) | 三轮各实现统计及两套划分的预测摘要、输出差异记录 |
| [acceptance.json](acceptance.json) | 预设判据的通过情况、配对 P95 降幅和精度差值 |
| [pilot.csv](pilot.csv) | 独立的早期 6 轮试验，AP_S 为百分数，mean_ms 为每张原图平均毫秒数。空值代表没有对应测速 |

**如何复核。** 同一划分两行的 `AP_S` 相减后乘以 100 即为百分点差。每轮从 `rounds.json` 读取两条路径的 `p95`，按 `100 × (1 − 候选 / 参照)` 计算降幅，最后取三轮中位数。`_00` 表示基准实现，`_11` 启用输入缓冲复用和候选框预筛选。

本目录保留汇总数据，足以复算配对差值和三轮统计。完整预测数组和 A1–H1 权重未随本次文档更新发布。首批六组的离线复核脚本仅针对原归档。
