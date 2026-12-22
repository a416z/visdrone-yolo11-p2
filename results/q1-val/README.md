# Q1 · 小目标 NWD 辅助损失数据

[项目首页](../../README.md) · [分析与公式](../../docs/q1-nwd.md) · [同机 H 对照](../backbone-val/)

Q1-s1、Q1-s2 分别表示种子 1、2。两组各从同种子 B 的第 100 轮权重微调 20 轮，模型均采用 H。保留两个未达标结果便于后续配对比较。未将 Q1 设为默认训练配置。

## 离线复核

在仓库根目录运行，使用 Python 3.9 及以上版本的标准库。

```bash
python tools/verify_backbone.py
python tools/verify_q1.py
python tools/plot_q1.py
```

[校验程序](../../tools/verify_q1.py)对照既有 H 记录检查训练轮次、父权重和抽样数据流摘要、类别宏平均、密集图计数及 22 项配对统计。输出中种子 1 的 AP_S、AP_L 和种子 2 的 AP_S 低于下限是本次实验结论。最后一条命令重建[逐类图](../../docs/q1-classes.svg)。

| 文件 | 说明 |
| --- | --- |
| [protocol.json](protocol.json) | 新增损失参数与提升目标。数据划分、训练配方、评分环境和单种子下限沿用 [H 协议](../backbone-val/protocol.json) |
| [training.csv](training.csv) | 训练摘要。恢复前轮次用竖线分隔，优化器和 EMA 恢复，增强随机状态未恢复。摘要字段沿用[对照数据字典](../backbone-val/README.md#数据字典) |
| [epochs.csv](epochs.csv) | 40 条逐轮记录。time 是累计训练秒数，训练器指标为 0–1 比值 |
| [val.csv](val.csv) | 第 20 轮末权重的独立评分，dense_hits 和 at_cap 分母分别为 13,435 个小目标和 548 张图像 |
| [classes.csv](classes.csv) | 每个种子 10 类的 20 项指标。与[对照](../backbone-val/classes.csv)按种子、类别配对 |
| [contrasts.csv](contrasts.csv) | Q1 减 H 的两个单种子差、均值和样本标准差。先求差再四舍五入 |

`_pct` 表示百分数，`_pp` 表示百分点。原框架 loss 文件摘要与训练时加载的 NWD 扩展摘要分开记录。公开数据用于复算统计，未包含本地训练包装器、检查点和逐框预测。
