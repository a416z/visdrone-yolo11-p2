# Q2 · 正样本分配实验数据

[结论与逐类图](../../docs/q2-assignment.md) · [训练模块](../../experiments/q2/) · [实验归档](../README.md)

本目录的 H1、H2 是本轮新训练的对照。C1、C2 代表 Q2-C，数字表示种子。每个种子使用同一 B 末轮权重独立初始化两组 H 结构。这里的 C 与早期检测尺度实验中的模型 C 无关。

## 离线复核

从仓库根目录运行，使用 Python 3.9 及以上版本的标准库。

```bash
python tools/verify_q2.py
python tools/plot_q2.py
```

[校验脚本](../../tools/verify_q2.py)检查回放收支、训练来源与两份核心源码的 SHA-256，复算十类宏平均、覆盖率、配对差值和判定。输出 `Within limits: True. Adopt Q2-C: False.` 表示两组均在退化容许范围内，提升幅度和方向不满足采用条件。[绘图脚本](../../tools/plot_q2.py)从逐类表重建 [SVG](../../docs/q2-classes.svg)。

公开表格可用于复算统计。配对输入和权重的摘要可供对照，未公开原始数据流、检查点或逐框预测。仅凭摘要无法重新检查每一批数据，也无法重新执行模型评分。

## 数据字典

| 文件 | 内容 |
| --- | --- |
| [protocol.json](protocol.json) | 与[主干实验](../backbone-val/protocol.json)一致的训练配方、验证环境和四项下限，另记 Q2 采用条件、回放阈值、短训耗时、初训和 C2 恢复时的源码摘要 |
| [training.csv](training.csv) | 每组的初始化、轮数、微移前全程输入记录摘要和末轮权重摘要。`images` 为含重复的训练输入次数，`moved_images` 为实际平移次数，`new_geo` 为新增框内网格中心覆盖的框次 |
| [epochs.csv](epochs.csv) | 四组共 80 条训练器日志。`time` 为累计秒数，precision、recall 和 mAP 为 0–1 比值。独立验证使用末轮权重 |
| [val.csv](val.csv) | 548 张原图的 22 项独立评分与权重摘要。按原始比例与固定分母还原 `dense_hits` 和 `at_cap` 两项整数计数 |
| [classes.csv](classes.csv) | 四组各 10 类、每类 5 个面积范围 × 4 项指标。按 `run` 和 `category` 索引 |
| [support.csv](support.csv) | 各类各尺度的有效标注框数和涉及的图像数。用[项目清洗规则](../../evaluation/visdrone_ignore.py)处理原始 val 标注，仅计有效的 1–10 类 |
| [contrasts.csv](contrasts.csv) | 同种子 C 减 H 的配对差、两次配对差的均值与样本标准差，均以未舍入分数计算 |
| [replay.csv](replay.csv) | 冻结权重下各候选方案的回放计数，按输入批次、权重状态、增强阶段和面积分组 |
| [donors.csv](donors.csv) | Q2-C 回放中让出正样本的框数、转移点数、最高 IoU 和软标签总权重。后缀 0、1 分别为微移后转移前、转移后，`_down` 为数值下降的框数 |

**评分单位。** `_pct` 为百分数，`_pp` 为百分点。面积按原图像素计算，tiny ≤ 256，S ≤ 1,024，M 为 1,024 至 9,216，L ≥ 9,216，单位为 px²。各区间包含边界，tiny 是 S 的子集。有效标注共 38,599 个，其中 14 个边界框在相邻尺度中重复计入。AP 和 AR@500 按类别等权平均。

**密集图与触顶。** 137 张密集图各含至少 67 个有效小目标。`crowded_hit_rate_pct` 为 13,435 个小目标中有同类预测框满足 IoU ≥ 0.50 的比例，同一预测可覆盖多个标注。AR@500 使用一对一匹配。`cap_rate_pct` 表示 548 张图中预测数达到 500 个的图像比例。

**回放分组。** `arm` 为 A（微移）、B（转移）、C（联合）。`panel` 为原批次或新批次。每套输入包括开启和关闭 Mosaic 各 64 批，`all` 合并两阶段。`init1/2` 为由 B 移植的初始 H，`last1/2` 为历史 H 末轮权重。按增强后面积将框分为 tiny（≤ 256 px²）和 other（其余）。有效点的软标签分数和须大于零。

**回放计数。** `zero_h` 和 `zero_candidate` 为两侧没有有效正样本的框数。`gain` 记录从无到有，`lost` 记录从有到无。两侧差额应满足 `zero_h − zero_candidate = gain − lost`，下降幅度为 `drop_pp = 100 × (gain − lost) / n`。不同权重状态共用数据，不能累加为独立样本量。
