# Q3–Q9 · VisDrone2019-DET val

[结果解读](../../docs/q9.md) · [前期诊断](../../docs/q3-q8.md) · [推理入口](../../experiments/q9/)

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
