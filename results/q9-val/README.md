# Q3–Q9 · VisDrone2019-DET val

[阶段成果展示](../../docs/milestones.md) · [结果解读](../../docs/q9.md) · [前期诊断](../../docs/q3-q8.md) · [推理入口](../../experiments/q9/)

在仓库根目录运行以下命令。只需 Python 标准库，建议 3.9 或更高版本。

~~~bash
python results/q9-val/verify.py
python results/q9-val/verify.py --plot
~~~

第一条复核 9 种配置的双种子均值、D/E 的 P95 和阶段目标。第二条另行重建首页 SVG。输入为汇总分数与逐图时间，不包含模型、图像或逐框预测，不能从头重算 AP。

| 文件 | 内容 |
| --- | --- |
| [scores.csv](scores.csv) | H1、H2 与均值，AP 和 AR 均为百分数。base 为 640，predcrop 为 Q8，full 为 640 与 1024 全图融合 |
| [H1](H1/pipeline.json) · [H2](H2/pipeline.json) | 最终 D/E 每个种子各 548 次计时，单位 ms，P95 采用线性插值 |
| [普通推理](bench.json) · [图回放](graph.json) | H1 的 128 张短测，不与全量延迟合并 |
| [env.json](env.json) | 数据索引、权重 SHA-256 和基础推理环境。最终计时另启用 CUDA Graph |
| [Q5–Q8](q58-scores.csv) · [测速一](q58-bench.json) · [测速二](q58-bench2.json) | high/low 指全局高频或低频衰减，bg/fg 按真值分区，gtcrop 由真值选区 |
| [平移 H1](H1/shift.json) · [平移 H2](H2/shift.json) | counts 按水平偏移在外、垂直偏移在内排列，lost 去掉原位，以比例表示 |
| [Q4 评分](q4-scores.csv) · [Q4 命中](q4-hits.csv) | base 和 support 分别为原始和邻框加权排序，后缀为 NMS 阈值乘 100 |
| [Q3 配对](q3-paired.csv) | 同种子 Q2-C 相对 H 的新增、丢失和未命中阶段 |

## 逐图命中与选区示例

[阶段成果展示](../../docs/milestones.md)比较 Q2 对照权重在全图 640 与 Q9-D 两种推理策略下的输出。对两个种子分别统计，没有混合两个模型的预测。未重新训练或重新选择权重。

- [stage-hits.csv](stage-hits.csv) 每行一张图。index 为验证集 JPG 文件名排序后的序号，从 0 起。small 为忽略区处理后类别 1–10、有效且原图面积 ≤1,024 像素²的标注个数。各列按种子、IoU 百分数、统计量命名。例如 H1_50_base 为种子 1 在全图 640 下的命中数，gain 是 Q9-D 新命中的标注数，loss 是全图命中而 Q9-D 未命中的标注数。Q9-D 命中数为 base + gain − loss。
- [stage-window.json](stage-window.json) 按 small 升序排列 137 张密集图，同数时用 index 排序，取第 69 张的 H1 数据。shape 为原图宽高，window 为选中窗口的左上角和宽高比例，candidates 为符合条件的预测框数量。counts 的 7 × 7 个数按候选窗口左上角位置排列。spatial 将全图预测中心汇总到 18 行、32 列，绘图时圆面积与计数成正比。窗口计数直接取自未分箱的坐标。档案不包含原图或逐个目标的坐标。
- **匹配规则。** 每路先按项目规则裁至 500 框并清理忽略区。在同一图像同一类别内，预测按分数降序与未分配的小目标匹配，优先匹配达到阈值且 IoU 最大的标注。按标注身份逐一比对，阈值 0.50 和 0.75 各自独立匹配。与早期允许同框覆盖多个标注的覆盖率分开计算。
- **图像统计。** 图中占比的分子是 H1、H2 下均满足 gain > loss 的图像数，分母是该组的图像总数。24 张无有效小目标的图保留在 CSV 和 AP 评分中。密集组采用 [Q2 的每图 67 个小目标门槛](../q2-val/README.md)，分组用标注，实际选区只用预测。

在仓库根目录执行以下命令。第一条用标准库核对 Q4 基准命中总数、每图计数约束、样本选择和两幅 SVG。第二条从已归档统计重绘图表。

~~~bash
python tools/plot_stage.py
python tools/plot_stage.py --plot
~~~

[采集脚本](../../tools/collect_stage_hits.py)供持有原始验证集及实验预测缓存的复核者使用。需要仓库的评测依赖。两套缓存各含 H1、H2 子目录，文件名从 0000.npz 到 0547.npz。全图缓存读取 base，局部缓存读取 D 和 Dwin。预测数组使用原图坐标 x、y、宽、高、置信度和从 1 开始的类别编号。例中输出单独保存，便于与归档核对。

~~~bash
python -m tools.collect_stage_hits --images path/to/val/images --annotations path/to/val/annotations --base path/to/diag58 --q9 path/to/q9 --output runs/stage-check
~~~
