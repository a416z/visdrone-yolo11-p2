# YOLO11-P2 航拍小目标检测

在 YOLO11n 上增加步长为 4 的 P2 分支，检测 VisDrone 航拍图像中的行人、车辆等十类目标。项目对比标准 P2、轻量回归头、静态三头和动态分块，并测量单帧推理延迟。

[六组实验报告](docs/seed1.md) · [数据与复核](results/seed1/README.md) · [模型结构](docs/architecture.md) · [快速预测](#快速预测) · [权重下载](https://github.com/a416z/visdrone-yolo11-p2/releases) · [文档索引](docs/README.md)

## 最新验证

**2026-12-15 · 六组训练共 360 轮 · seed 1**

标准 P2 **B1** 的小目标 AP 最高，达到 **6.227%**。轻量三头 **F1** 仅有 **1.882 M** 参数，在同为 120 轮时，比基线 D1 的小目标 AP 高 **1.171 个百分点**，大目标 AP 低 **1.624 个百分点**。

![六组末轮模型在 VisDrone test-dev 的小目标 AP、整体 AP 与原版 P95](docs/seed1-overview.png)

图中各组使用相同的原版推理实现。A1–C1 各训练 100 轮。D1 从 A1 继续训练 20 轮，E1 和 F1 从同一 C1 分别保留和裁去 P5，再各微调 20 轮。所有指标取阶段末轮权重。

## 成果结论

| 要回答的问题 | test-dev 实测 | 判定 |
| --- | --- | --- |
| 同为 120 轮，F1 对 D1 有多少收益？ | 整体 AP **+0.887**、AR500 **+3.886** 个百分点。407 张拥挤图净多命中 **3,485** 个小目标 | 本种子达标 |
| 裁去 P5 的代价有多大？ | F1 对 E1 参数减少 **28.23%**，小目标 AP 变化 −0.002 个百分点，原版 P95 配对降幅 **7.13%** | 通过 |
| 轻量回归头能否保持标准 P2 精度？ | C1 比 B1 的算量低 **22.44%**，小目标 AP 和整体 AP 分别下降 0.199、0.416 个百分点 | 未达精度线 |
| 两项推理优化是否有效？ | 同一 F1 权重 P95 从 **17.276** 降至 **15.849 ms**，配对降幅 **8.84%**。两划分 2,158 张图输出一致 | 通过 |

**如何选模型**　精度优先可先复测 B1。模型大小受限时可评估 F1。两者都需要结合实际设备测速。D1 和 F1 同时启用锁页输入与预筛后处理时，D1 的 P95 为 **15.462 ms**，比 F1 快 **0.387 ms**。当前仅完成一套配对种子，结论限于本次回归测试。

[训练曲线与十类差异](docs/seed1-details.png) · [双划分精度](results/seed1/accuracy-500.csv) · [十路测速](results/seed1/latency.csv) · [验收明细](results/seed1/acceptance.json) · [实验设计](docs/integrated-training-evaluation.md)

## 优化路线

```mermaid
flowchart TD
    B0["YOLO11n 基线 · P3–P5"] -->|增加 stride 4 分支| P2["原 P2 · P2–P5"]
    P2 -->|分别替换 P2 回归头| Light["R32 / R32DW / PPT"]
    Light -->|以 PPT 四头为起点| PPT["PPT 四头 · 100 轮权重"]
    PPT -->|固定裁除 P5| Static["静态 P2–P4"]
    PPT -->|P3 查询选择 P2 位置| Sparse["动态 P2 分块"]
    Sparse --> Quota["C20 单查询 · 预测块数并选 Top-K"]
    Static --> Runtime["合并实现 · 锁页输入与等价后处理"]
    Quota --> Runtime
```

[网络结构图](docs/architecture.md) · [三篇论文与分块实现](docs/optimization-results.md#论文思想与项目实现) · [查询与配额实验](docs/query-budget-followup.md) · [全量四路对照](docs/direct-comparison.md)

## 历史实验导航

| 实验 | 主要结果与入口 |
| --- | --- |
| 12 月 14 日阶段定版 · seed 0 | [静态三头复测](docs/phase-final.md)的 AP_S 为 6.229%，同权重 P95 从 14.150 降至 12.664 ms。[推理入口](phase_final.py) · [验收脚本](accept_final.py) |
| 静态三头与 C20 动态分块 | [四路同场对照](docs/direct-comparison.md)中两条合并路径的 P95 分别为 15.450、20.180 ms。场次与上行不同 |
| 动态查询与预算 | [C20 单查询](docs/query-budget-followup.md)平均输出位置减少 64.6%。严格预算下最佳在线策略保留 5,260 个 P2 独有目标，距验收线差 12 个 |
| 服务器配对测速 | [三头与四头复测](docs/optimization-results.md#候选框上限与复训核验) · [预处理与后处理独立对照](docs/runtime-results.md) |

## 五组正式结果

VisDrone2019-DET test-dev（1,610 张），640 输入。五组采用同一训练配方，均使用 seed 0、第 100 轮的 `last.pt`。AP<sub>S</sub> 按原图框面积 ≤ 1,024 px² 统计。

| 模型 | 参数量 | GFLOPs ↓ | AP50–95 ↑ | AP<sub>S</sub> ↑ | AR500 ↑ | 权重 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| YOLO11n（B0） | 2.592 M | **6.45** | 13.15% | 5.03% | 22.18% | [下载][b0] |
| 原 P2 | 2.668 M | 10.38 | **14.32%** | 6.05% | 26.19% | [下载][p2] |
| R32 | 2.629 M | 8.37 | 14.13% | 6.10% | 25.86% | [下载][r32] |
| R32DW | 2.613 M | 7.58 | 14.00% | 6.06% | 25.82% | [下载][r32dw] |
| PPT | 2.622 M | 8.04 | 14.09% | **6.14%** | **26.20%** | [下载][ppt] |

[完整指标 CSV](results/formal/comparison.csv) · [精度与算量图](docs/comparison.png) · [训练曲线](docs/training-curves.png) · [实验协议](results/formal/protocol.json)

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

以下示例使用已发布的 **seed 0 PPT 四头**。本轮 seed 1 权重和 12 月 14 日三头交付权重未随仓库发布。

将 [PPT 正式权重][ppt] 放入 `weights/formal/`，执行预测。将 `--device cpu` 改为 `--device 0` 可使用 GPU。结果写入 `runs/predict/`。

```bash
python predict.py --weights weights/formal/PPT_seed0_epoch100_last.pt --source /path/to/image.jpg --device cpu
```

[v0.2.0](https://github.com/a416z/visdrone-yolo11-p2/releases/tag/v0.2.0) 提供五组正式权重。[v0.1.0](https://github.com/a416z/visdrone-yolo11-p2/releases/tag/v0.1.0) 提供匹配的六轮 R32DW 检测器与查询头，用于 [分块复现](docs/quickstart.md#查询头与分块推理)。本文的 PPT 融合与三头测速权重见 [实验范围说明](docs/optimization-results.md#当前结论)。

## 文档与代码

| 入口 | 内容 |
| --- | --- |
| [文档索引](docs/README.md) | 按结构精度、查询配额、执行效率和复现入口查阅 |
| [使用指南](docs/quickstart.md) · [数据转换](docs/data.md) · [复现说明](docs/reproduction.md) | 安装、训练、评分与评测口径 |
| [结果归档](results/README.md) | 正式指标、训练曲线、后续对照和权重校验 |
| [模型配置](configs/models/) · [模型构建](models/) · [分块推理](sparse/) | 网络定义、回归头替换与推理实现 |
| [train.py](train.py) · [evaluate.py](evaluate.py) · [predict.py](predict.py) | 训练、评估与预测入口 |

## 许可证与来源

项目使用 [AGPL-3.0](LICENSE)，保留 [Ultralytics](https://github.com/ultralytics/ultralytics) 原始许可证。依赖固定到本项目 [已验证的 Ultralytics 提交](https://github.com/a416z/ultralytics-main/tree/d67aaaacd79822d93f775454ea10b9e3a272d5d3)。VisDrone 数据按 [官方使用条款](https://github.com/VisDrone/VisDrone-Dataset) 获取。

[b0]: https://github.com/a416z/visdrone-yolo11-p2/releases/download/v0.2.0/B0_seed0_epoch100_last.pt
[p2]: https://github.com/a416z/visdrone-yolo11-p2/releases/download/v0.2.0/P2_seed0_epoch100_last.pt
[r32]: https://github.com/a416z/visdrone-yolo11-p2/releases/download/v0.2.0/R32_seed0_epoch100_last.pt
[r32dw]: https://github.com/a416z/visdrone-yolo11-p2/releases/download/v0.2.0/R32DW_seed0_epoch100_last.pt
[ppt]: https://github.com/a416z/visdrone-yolo11-p2/releases/download/v0.2.0/PPT_seed0_epoch100_last.pt
