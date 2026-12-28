# YOLO11-P2 · 航拍图像小目标检测

**[阶段成果展示](docs/milestones.md)**　·　[快速预测](#快速预测)　·　[网络结构](docs/architecture.md)　·　[Q9 推理代码](experiments/q9/)　·　[数据与复核](results/README.md)　·　[基准权重](https://github.com/a416z/visdrone-yolo11-p2/releases)

航拍图缩到 640 像素时，远处的行人和车辆可能只剩几个像素。我们给 YOLO11n 增加 P2 检测层，保留更细的空间信息。在最新的 Q9 实验中，模型先看整图，再从原图里挑一个小目标集中的窗口放大，最后按目标大小合并两次预测。

## 阶段成果

| 研究问题 | 实验发现 | 证据 |
| --- | --- | --- |
| 如何保留更多小目标细节？ | 同等训练预算下，P2–P4 模型 H 比 YOLO11n 基线的小目标 AP 高 **1.319 个百分点**。 | [结构对照 · test-dev，1,610 张](docs/paired-study.md) |
| 只多推理一次，应该看哪里？ | Q9-D 在 49 个位置中选一处放大。同一套 H 权重的小目标 AP 从 **9.839% 升至 15.058%**，大目标 AP 从 39.227% 变为 39.299%。 | [局部放大 · val，548 张](docs/q9.md) |
| 平均提升覆盖多少场景？ | **137 张密集图中有 129 张**在两个随机种子下都多检出了小目标，匹配标准为同类且 IoU ≥ 0.50。 | [逐图对照 · val](docs/milestones.md#第四阶段-平均提升来自多少张图) |

表中 AP 取两个随机种子的均值。结构实验和局部放大实验使用不同数据划分，增益不能相加。

[![验证集实例。比较 49 个窗口的预测小框中心数，只放大其中一个，最终小目标命中从 57 个增至 68 个。](docs/stage-window.svg)](docs/milestones.md)

**Q9-D 选区示例**（VisDrone val，样本 0085，H1）。左图第 6 行第 3 列对应右图实线框。虚线内有 155 个小框预测中心。以 IoU ≥ 0.50 逐一匹配标注，局部放大后新增 19 个命中、丢失 8 个，命中数从 57 增至 68。

**[阅读完整阶段报告 →](docs/milestones.md)**　[逐图收益分布](docs/stage-hits.svg)　[诊断过程](docs/q3-q8.md)　[离线复核](results/q9-val/)

## 最新进展 · Q9 局部放大

**2026-12-24 · VisDrone2019-DET val · 548 张图像 · 两个随机种子**

| 方案 | 小目标 AP | 极小目标 AP | 整体 AP | 大目标 AP | P95 延迟 |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Q9-D · 固定窗口大小** | 15.058% | **9.730%** | 21.111% | **39.299%** | **11.05 ms** |
| Q9-E · 自适应大小 | **15.275%** | 9.729% | **21.129%** | 39.276% | 11.33 ms |

**下一轮以 Q9-D 为基线。** 两个种子分别达到全部目标。Q9-E 的小目标 AP 更高，种子 1 的整体 AP 为 20.971%，略低于 21% 目标。表中精度取均值，延迟取两次 P95 的较大值，使用 RTX 2080 Ti、FP32、batch 1，不含读盘解码。

> Q9 只在验证集评估，尚未更新默认预测入口或发布权重。下方 test-dev 表格评估的是单次全图检测。

<details>
<summary>查看全图 640、全图 1024、固定象限与滑动选区的精度对照</summary>

[![不同输入策略下的小目标与大目标 AP 对照](docs/q9.svg)](docs/q9.md)

[完整消融与测速](docs/q9.md) · [Q3–Q8 诊断](docs/q3-q8.md) · [推理代码](experiments/q9/) · [原始数据与离线复核](results/q9-val/)

</details>

<details>
<summary>前期实验 · 正样本分配、定位损失与混合精度</summary>

**2026-12-23　正样本分配实验结束，保留 H。** Q2-C 结合整图微移和正样本重新分配。在 VisDrone2019-DET 验证集的 548 张图像上，相对本轮重训的 H，小目标 AP 分别变化 **+0.065 和 −0.024 个百分点**，平均 **+0.021**。极小目标召回率两次均提高，但小目标 AP75 两次均下降，未达到两个种子均提高小目标 AP 且平均提升至少 0.30 个百分点的采用条件。

[结果与逐类图](docs/q2-assignment.md) · [80 轮日志与离线复核](results/q2-val/) · [实验代码](experiments/q2/)

**2026-12-22　小目标辅助损失。** 为小目标增加 NWD 辅助损失后，两个种子的 AP<sub>S</sub> 分别下降 **0.062 和 0.067 个百分点**。卡车和公交车的平均降幅最大。[逐类分析与续训限制](docs/q1-nwd.md) · [40 轮日志与复核](results/q1-val/)

**混合精度推理。** 使用原 H 权重，R3 从解码开始保留 FP32。在 RTX 4070 Laptop GPU 上，相对 FP32 CUDA Graph 的同场短测 P95 分别降低 **18.64% 和 17.94%**。每组连续运行 15 分钟后，按分钟统计的 P95 中位数约为 **9.06 ms**。短测与连续运行的差距仍待解释。[完整测试条件与数据](results/r3-val/) · [推理实现](infer_r3.py)

</details>

## 主干网络消融

**2026-12-17　VisDrone2019-DET 验证集**　固定 P2–P4 检测头，比较三种主干结构。移除 C2PSA 后，小目标 AP 平均下降 **0.593 个百分点**。同时移除第 8 层 C3k2 和第 10 层 C2PSA 后，降幅扩大至 **1.030 个百分点**。

[![三种主干结构的小目标 AP 均值。H 为 9.832%，L 为 9.239%，J 为 8.803%。两次观测中 H 均最高。](docs/backbone-val.svg)](docs/backbone-ablation.md#验证集结果)

**图 1　主干结构与小目标平均精度。** 每个种子下三组均从同一份标准四尺度模型 B 的第 100 轮权重独立微调 20 轮，共新增 120 轮。与 H 相比，L 和 J 的参数量分别减少 12.96% 和 30.91%，但在两个种子下均未达到预设精度与召回要求。

本轮采用同机重新微调的 H 作对照，仅评测 val 的 548 张图像。L 和 J 尚无 test-dev 评分或实测延迟。

[逐种子对照](docs/backbone-ablation.md#验证集结果) · [微调曲线与续训记录](docs/backbone-ablation.md#微调曲线与断点续训) · [三组模型配置](configs/models/ablation/) · [数据与离线复核](results/backbone-val/)

## 主要结果

**检测尺度对照 · test-dev**　P2–P4 模型 **H** 相对原始基线 **D** 的小目标平均精度（AP<sub>S</sub>）提高 **1.319 个百分点**，平均召回率（AR@500）提高 **4.079 个百分点**。大目标 AP 降低 1.850 个百分点，两个种子下 H 的单帧 P95 延迟均高于 D。

下表报告两个随机种子在 1,610 张 test-dev 图像上的平均结果。各模型均累计训练 120 轮，采用 640 × 640 输入和每图 500 框上限。

| 模型 | 检测尺度 | AP<sub>S</sub> ↑ | AP ↑ | AR@500 ↑ | AP<sub>L</sub> ↑ | 参数量 | GFLOPs |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| D · YOLO11n | P3–P5 | 4.921% | 13.280% | 22.266% | **33.999%** | 2.592 M | **6.509** |
| G · 标准四尺度 | P2–P5 | 6.229% | 14.236% | 26.321% | 32.237% | 2.668 M | 10.441 |
| H · 标准三尺度 | P2–P4 | **6.241%** | **14.265%** | **26.344%** | 32.149% | **1.927 M** | 9.846 |

<details>
<summary><strong>查看两个随机种子的分尺度精度与召回率差值图</strong></summary>

[![H 相对 D 的配对差值。两个种子的小目标 AP 分别提高 1.470 和 1.169 个百分点，大目标 AP 分别降低 1.303 和 2.397 个百分点。](docs/paired-effects.svg)](docs/paired-study.md#同训练预算对照)

**检测尺度调整对精度和召回率的影响。** 圆点和菱形分别表示随机种子 1 和 2 的配对差值，色条表示均值。各模型均训练 100 轮、微调 20 轮，使用末轮权重。输入 640 × 640，每图最多 500 框，差值按未舍入数据计算。

</details>

**模型选择。** 密集小目标场景优先评估 H。407 张密集图像中，有 374 张在两个随机种子下均比 D 覆盖更多小目标。对大目标精度或尾延迟有严格要求时，建议同时评估 D。

[逐种子指标](docs/paired-study.md#同训练预算对照) · [密集场景与类别分析](docs/paired-study.md#密集场景覆盖率) · [推理延迟](docs/paired-study.md#推理性能) · [离线复核](results/paired-seeds/README.md#离线复核)

## 网络结构

对输入图像中 16 × 16 像素的目标，步长为 8 的 P3 特征图上约有 2 × 2 个空间位置与之对应。P2 将步长减至 4，覆盖范围增至约 4 × 4 个位置。新增分支将上采样后的 P3 特征与主干第 2 层的浅层特征拼接，融合后用于分类和边界框回归。

[![H 的主干、特征融合与检测路径。P5 深层特征参与融合，P2、P3 和 P4 用于预测。](docs/p2-path.svg)](docs/architecture.md)

**图 2　H 的特征融合与预测路径。** 绿色表示新增的 P2 分支。移除原四尺度网络的第 20–22 层及 P5 预测头后，主干第 10 层继续参与特征融合。图中标注裁剪后的层号。

[H 三尺度模型 YAML](configs/models/ablation/yolo11n-p2-h.yaml) · [B 四尺度模型 YAML](configs/models/yolo11n-p2-head64.yaml) · [检测层索引与通道配置](docs/architecture.md) · [模型构建代码](models/)

## 结构消融

以下配对均来自[检测尺度实验](docs/paired-study.md)，使用同一批 test-dev 评测结果。

| 实验变量 | 配对 | ΔAP<sub>S</sub> | ΔAP | ΔAP<sub>L</sub> |
| --- | --- | ---: | ---: | ---: |
| 引入 P2 检测分支 | G − D | +1.308 | +0.955 | −1.762 |
| 裁剪 P5 专用预测路径 | H − G | +0.012 | +0.029 | −0.088 |
| 调整三尺度预测层 | H − D | +1.319 | +0.985 | −1.850 |

表中数值为两次同种子配对差值的均值，单位为百分点。小目标精度增益主要来自 P2。G 和 H 从同一份四尺度权重独立微调，裁剪 P5 后参数量减少 **27.75%**，小目标 AP 接近。

**推理延迟。** 在 RTX 4070 Laptop GPU 上，H 相对 G 的基准实现 P95 延迟分别降低 **8.83% 和 9.28%**。启用输入缓冲区复用与候选框预筛选后，降幅分别为 8.95% 和 6.93%。各批次均按轮配对后取中位数。[测速方法与原始记录](docs/paired-study.md#推理性能)

**轻量化对照。** 种子 1 下，轻量回归头 F1 相对 H1 减少了 23.79% 的计算量，小目标 AP 下降 0.299 个百分点，优化实现的 P95 增加 0.113 ms。[五种结构的同批次测试](docs/p2-study.md#五组同轮数对照)

<details>
<summary><strong>补充实验　SPD-Conv、SAHI、NWD 与动态分块</strong></summary>

| 方法 | 实验条件 | 主要观察 |
| --- | --- | --- |
| SPD-Conv | 6 轮，仅替换第 3 层下采样 | AP<sub>S</sub> 提高 0.57 个百分点，计算量增加 21.75% |
| SAHI | 同一份 6 轮模型权重，640 像素切片，重叠率 25% | AP<sub>S</sub> 提高 3.56 个百分点，平均延迟约为整图推理的 21.2 倍 |
| NWD（早期实验，区别于 [Q1 辅助损失](docs/q1-nwd.md)） | 100 轮，在验证集对照 CIoU | NWD 的 AP<sub>S</sub> 低 0.492 个百分点，主实验采用 CIoU + DFL |
| C20 动态分块 | 与静态轻量三尺度模型在同批图像上交替测试 | 动态分块 P95 高 4.730 ms |

各项采用独立对照，训练预算和计时条件不同。[实验设计与结果](docs/p2-study.md#补充实验)

</details>

## 评测范围

VisDrone2019-DET 包含航拍视角下的行人、车辆等十类目标，未标注无人机本体。主干网络和检测尺度消融均使用两个随机种子，轻量回归头 F 的对照仅使用种子 1。test-dev 已多次用于项目回归测试，同种子模型间的配对差值仅作描述性分析。跨场景泛化和机载视频系统的实时性仍需独立验证。

## 快速预测

公开版本 [v0.2.0](https://github.com/a416z/visdrone-yolo11-p2/releases/tag/v0.2.0) 提供五组 seed 0 基准权重。以下示例使用**标准 P2 四尺度模型**。[实验数据归档](results/README.md)提供离线复核脚本。新增微调权重未随本次更新发布，R3 需要另备指定的本机 H 权重。

**1. 配置环境**　支持 Python 3.9–3.13。GPU 环境参见 [PyTorch 安装说明](docs/quickstart.md#gpu-安装)。

```bash
git clone https://github.com/a416z/visdrone-yolo11-p2.git
cd visdrone-yolo11-p2
python -m venv .venv
```

Windows PowerShell 执行 `./.venv/Scripts/Activate.ps1`，Linux 执行 `source .venv/bin/activate`。激活虚拟环境后运行 `python -m pip install -r requirements.txt`。

**2. 运行预测**　将[标准 P2 权重][p2]放入 `weights/formal/`，将示例图像路径替换为本地文件路径。

```bash
python predict.py --weights weights/formal/P2_seed0_epoch100_last.pt --source /path/to/image.jpg --device cpu
```

结果保存在 `runs/predict/`。使用第一张 GPU 时指定 `--device 0`。[模型校验与评估](docs/quickstart.md#权重与正式评分) · [分块推理示例](docs/quickstart.md#查询头与分块推理)

## 实验归档

[主干网络消融](docs/backbone-ablation.md) · [双随机种子配对分析](docs/paired-study.md) · [种子 1 八组扩展实验](docs/p2-study.md) · [首批六组消融实验](docs/seed1.md) · [历次数据归档](results/README.md)

<details>
<summary><strong>基准模型权重、训练曲线与分块推理实验</strong></summary>

### 五组基准实验 · 随机种子 0

VisDrone2019-DET test-dev，输入分辨率 640 × 640。各模型采用相同训练超参数和第 100 个 epoch 的检查点。下表的计算量来自历史训练环境，跨实验比较需统一计算量统计工具和模型融合状态。

| 模型 | 参数量 | GFLOPs ↓ | AP ↑ | AP<sub>S</sub> ↑ | AR@500 ↑ | 权重 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| YOLO11n（B0） | 2.592 M | **6.45** | 13.15% | 5.03% | 22.18% | [下载][b0] |
| 标准 P2 | 2.668 M | 10.38 | **14.32%** | 6.05% | 26.19% | [下载][p2] |
| R32 | 2.629 M | 8.37 | 14.13% | 6.10% | 25.86% | [下载][r32] |
| R32DW | 2.613 M | 7.58 | 14.00% | 6.06% | 25.82% | [下载][r32dw] |
| PPT | 2.622 M | 8.04 | 14.09% | **6.14%** | **26.20%** | [下载][ppt] |

[完整指标 CSV](results/formal/comparison.csv) · [精度与计算量](docs/comparison.png) · [训练曲线](docs/training-curves.png) · [实验协议](results/formal/protocol.json)

### 补充实验

| 实验 | 主要结果 |
| --- | --- |
| [P2–P4 三尺度模型复测](docs/phase-final.md) | 12 月 14 日，固定权重的 AP<sub>S</sub> 为 6.229%，推理优化使 P95 从 14.150 ms 降至 12.664 ms。[推理代码](phase_final.py) · [评估脚本](accept_final.py) |
| [静态检测头与动态分块对照](docs/direct-comparison.md) | 12 月 11 日的独立测试中，三尺度模型与 C20 在启用相同推理优化后的 P95 分别为 15.450 和 20.180 ms |
| [动态分块预算分析](docs/query-budget-followup.md) | C20 相对稠密四尺度检测器平均减少 64.6% 的预测位置。在 30,660 个有效分块的验证集预算内，最佳在线策略保留 5,260 个 P2 独有目标，低于预设的 5,272 个 |
| [检测数量上限敏感性分析](docs/optimization-results.md#候选框上限与复训核验) | 在 RTX 2080 Ti 上对比每图 500 与 1,000 个检测结果上限，另见[预处理与后处理消融](docs/runtime-results.md) |

</details>

## 仓库导航

| 入口 | 内容 |
| --- | --- |
| [阶段成果展示](docs/milestones.md) | 从 P2 检测结构到 Q9 选区与融合，附真实窗口统计和逐图复核 |
| [文档索引](docs/README.md) | 网络架构、分块预算、推理性能与复现方法 |
| [使用指南](docs/quickstart.md) · [数据转换](docs/data.md) · [复现说明](docs/reproduction.md) | 环境配置、模型训练与评估协议 |
| [结果归档](results/README.md) | 基准指标、训练曲线、消融实验与权重校验 |
| [模型配置](configs/models/) · [模型构建](models/) · [分块推理](sparse/) | 网络定义、回归头替换与推理实现 |
| [train.py](train.py) · [evaluate.py](evaluate.py) · [predict.py](predict.py) | 训练、评估与预测入口 |

## 许可证与来源

项目使用 [AGPL-3.0](LICENSE)，保留 [Ultralytics](https://github.com/ultralytics/ultralytics) 原始许可证。依赖固定到本项目 [已验证的 Ultralytics 提交](https://github.com/a416z/ultralytics-main/tree/d67aaaacd79822d93f775454ea10b9e3a272d5d3)。VisDrone 数据按 [官方使用条款](https://github.com/VisDrone/VisDrone-Dataset) 获取。

[b0]: https://github.com/a416z/visdrone-yolo11-p2/releases/download/v0.2.0/B0_seed0_epoch100_last.pt
[p2]: https://github.com/a416z/visdrone-yolo11-p2/releases/download/v0.2.0/P2_seed0_epoch100_last.pt
[r32]: https://github.com/a416z/visdrone-yolo11-p2/releases/download/v0.2.0/R32_seed0_epoch100_last.pt
[r32dw]: https://github.com/a416z/visdrone-yolo11-p2/releases/download/v0.2.0/R32DW_seed0_epoch100_last.pt
[ppt]: https://github.com/a416z/visdrone-yolo11-p2/releases/download/v0.2.0/PPT_seed0_epoch100_last.pt
