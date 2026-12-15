# YOLO11-P2 · 航拍图像小目标检测

本项目以 YOLO11n 为基线，在 VisDrone2019-DET 上评估**高分辨率特征融合、边界框回归分支轻量化和多尺度检测头裁剪**对检测精度与推理延迟的影响。新增的 P2 检测分支将最小输出步长从 8 降至 4，在 640 × 640 输入下提供 160 × 160 的预测网格。

[消融实验报告](docs/seed1.md) · [评估指标定义](docs/seed1.md#评估指标) · [网络架构](docs/architecture.md) · [实验数据与复核](results/seed1/README.md) · [快速预测](#快速预测) · [模型权重下载](https://github.com/a416z/visdrone-yolo11-p2/releases)

## 检测性能与推理延迟

**VisDrone2019-DET test-dev · 1,610 张图像 · 随机种子 1 · 2026-12-15**

标准四尺度检测器 **B1** 的小目标平均精度（AP<sub>S</sub>）为 **6.227%**，整体平均精度（AP）为 **14.209%**，平均召回率（AR@500）为 **26.351%**，三项指标均在本次六组实验中排名第一。

在累计训练 120 个 epoch 的条件下，**F1（P2–P4）** 相对 **D1（P3–P5）** 的 AP<sub>S</sub> 提高 **1.171 个百分点**，大目标平均精度 AP<sub>L</sub> 降低 **1.624 个百分点**。F1 的参数量减少 27.40%，单次前向计算量从 6.509 增至 7.504 GFLOPs。

![六组模型在相同推理配置下的小目标平均精度、整体平均精度与第 95 百分位单帧延迟](docs/seed1-overview.png)

图中各模型均使用基准推理实现。AP 在 0.50 至 0.95 的十个交并比（IoU）阈值上计算，对十个类别取宏平均。AP<sub>S</sub> 对应原图边界框面积 ≤ 1,024 px² 的目标。AR@500 限定每图最多 500 个检测结果。P95 表示单帧延迟的第 95 百分位数，计时范围从内存中的图像输入到 CPU 端检测结果输出。

## 结构消融与运行时优化

A1、B1、C1 分别训练 100 个 epoch。D1 在 A1 基础上微调 20 个 epoch。E1 与 F1 从同一 C1 检查点出发，分别保留和移除 P5 预测分支，再各微调 20 个 epoch。评估统一采用各阶段末轮检查点 `last.pt`。

| 实验变量 | 配对比较 | test-dev 结果 |
| --- | --- | --- |
| 高分辨率 P2 检测分支 | B1 相对 A1 | AP<sub>S</sub> 提高 **1.364** 个百分点，AR@500 提高 **4.138** 个百分点 |
| P2 边界框回归分支轻量化 | C1 相对 B1 | 全模型计算量降低 **22.44%**。AP<sub>S</sub> 和 AP 分别降低 0.199、0.416 个百分点，均超出预设容差 |
| P5 检测分支裁剪 | F1 相对 E1 | 参数量减少 **28.23%**，AP<sub>S</sub> 降低 0.002 个百分点，P95 延迟相对降幅为 **7.13%** |
| 相同训练轮数下的模型比较 | F1 相对 D1 | ΔAP 为 **+0.887** 个百分点，ΔAR@500 为 **+3.886** 个百分点。在 407 张密集场景图像中，按[小目标覆盖率定义](docs/seed1.md#评估指标)统计，覆盖数净增 3,485 个 |
| 固定权重的推理优化 | F1 优化实现相对基准实现 | P95 延迟中位数从 **17.276 ms** 降至 **15.849 ms**，三轮配对降幅中位数为 **8.84%**。val 与 test-dev 共 2,158 张图像的检测输出逐图一致 |

**延迟比较。** 推理优化包括复用锁页内存输入缓冲区和在非极大值抑制（NMS）前预筛选候选框。在 RTX 4070 Laptop GPU 上，D1 采用相同优化时，P95 为 **15.462 ms**，比 F1 低 **0.387 ms**。报告中的延迟降幅均按同轮配对计算后取中位数。

**适用范围。** 本次实验使用单一随机种子。test-dev 已多次用于项目回归测试，跨随机种子的稳定性和目标设备上的实时性能仍需独立验证。

[训练曲线与分类别结果](docs/seed1-details.png) · [检测指标](results/seed1/accuracy-500.csv) · [延迟分位数](results/seed1/latency.csv) · [评估判据](docs/seed1.md#预设判据与实验结果) · [实验协议](results/seed1/protocol.json)

## 网络架构与推理方法

```mermaid
flowchart TD
    B0["YOLO11n 基线 · P3–P5"] -->|融合步长为 4 的浅层特征| P2["标准四尺度检测器 · P2–P5"]
    P2 -->|缩减回归分支通道数| R32["R32 / R32DW"]
    P2 -->|分组卷积与深度可分离卷积| PPT["PPT 轻量回归分支 · P2–P5"]
    PPT -->|移除 P5 预测分支及专用融合层| Static["三尺度检测器 · P2–P4"]
    PPT -->|基于 P3 查询热图的空间稀疏推理| Sparse["C20 · 自适应 Top-K 分块选择"]
    Static --> Runtime["锁页内存复用与 NMS 前候选框预筛选"]
    Sparse --> Runtime
```

PPT 是本仓库对轻量化 P2 回归分支的配置标识。C20 是独立的动态分块实验，保留四个检测尺度。上图展示模型结构的演化，实际训练依赖见[实验分组](docs/seed1.md#模型配置与训练协议)。

[特征融合与检测头结构](docs/architecture.md) · [稀疏推理方法](docs/optimization-results.md#论文思想与项目实现) · [分块预算与查询策略](docs/query-budget-followup.md) · [推理实现对照](docs/direct-comparison.md)

## 历史实验与模型权重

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

## 快速预测

使用 Python **3.9–3.13**。项目已在独立 Python 3.9 环境通过安装与推理检查。GPU 用户可按 [GPU 安装说明](docs/quickstart.md#gpu-安装) 选择 PyTorch 构建。

```bash
git clone https://github.com/a416z/visdrone-yolo11-p2.git
cd visdrone-yolo11-p2
python -m venv .venv
```

Windows PowerShell 运行 `./.venv/Scripts/Activate.ps1`。Linux 运行 `source .venv/bin/activate`。激活后安装依赖。

```bash
python -m pip install -r requirements.txt
```

以下示例采用 **PPT 四尺度模型（P2–P5，随机种子 0）**。随机种子 1 的六组检查点及 12 月 14 日的三尺度模型权重未随仓库发布。

将 [PPT 模型权重][ppt] 放入 `weights/formal/`，执行预测。将 `--device cpu` 改为 `--device 0` 可使用 GPU。结果写入 `runs/predict/`。

```bash
python predict.py --weights weights/formal/PPT_seed0_epoch100_last.pt --source /path/to/image.jpg --device cpu
```

[v0.2.0](https://github.com/a416z/visdrone-yolo11-p2/releases/tag/v0.2.0) 提供五组基准模型权重。[v0.1.0](https://github.com/a416z/visdrone-yolo11-p2/releases/tag/v0.1.0) 提供匹配的六轮 R32DW 检测器与查询头，用于 [分块复现](docs/quickstart.md#查询头与分块推理)。PPT 特征融合与三尺度模型的权重发布范围见 [实验范围说明](docs/optimization-results.md#当前结论)。

## 文档与代码

| 入口 | 内容 |
| --- | --- |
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
