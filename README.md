# YOLO11-P2 航拍小目标检测

在 YOLO11n 上增加步长为 4 的 P2 检测分支，提高 VisDrone 航拍图像中的小目标覆盖。项目分别测量轻量回归头、静态三头、动态分块和推理链路优化的精度、算量与单帧延迟。

[最新结果](#成果结论) · [优化路线](#优化路线) · [实验数据](results/README.md) · [快速预测](#快速预测) · [训练与复现](docs/quickstart.md) · [权重下载](https://github.com/a416z/visdrone-yolo11-p2/releases)

## 成果结论

| 路线 | 已验证结果 | 报告 |
| --- | --- | --- |
| P2 与轻量回归 | AP<sub>S</sub> 从基线 **5.03%** 提升到原 P2 的 **6.05%**。PPT 达到 **6.14%**，全网算量比原 P2 低 **22.6%**。 | [结构对照](docs/optimization-results.md) |
| 静态 P2–P4 三头 | 配对复测在 500 和 1000 框上限下 P95 分别降 **8.85%** 和 **8.09%**，AP<sub>S</sub> 基本持平，AP<sub>L</sub> 下降约 **0.34–0.39 个百分点**。 | [配对复测](docs/optimization-results.md#候选框上限与复训核验) |
| C20 动态分块 | 最新单查询在 test-dev 平均输出约 **12,020** 个位置，比稠密四头少 **64.6%**。比 B10 净多保留 **72** 个 P2 独有目标，有效块只多 **0.51%**，P95 基本持平。 | [预算与查询复测](docs/query-budget-followup.md) |
| 预处理与后处理 | 两项独立 A/B 均通过 **1,610 张图**的检测输出一致性检查。后处理 P95 中位数 **6.243 → 6.054 ms**，输入缓冲复用 **6.458 → 5.666 ms**。 | [延迟分段和完整对照](docs/runtime-results.md) |

**当前验收进度。** 在验证集的严格档 **30,660 个有效块**下，在线最佳结果是 **5,260** 个 P2 独有目标，距原预算 B10 的 **5,272** 个还差 12 个。后处理和输入缓冲已各自通过测试，组合配置与静态三头还需同场计时。 [截至 2026-12-10 的数据与校验](results/followup/2026-12-10/README.md)

## 优化路线

```mermaid
flowchart TD
    B0["YOLO11n 基线 · P3–P5"] -->|增加 stride 4 分支| P2["原 P2 · P2–P5"]
    P2 -->|分别替换 P2 回归头| Light["R32 / R32DW / PPT"]
    Light -->|以 PPT 四头为起点| PPT["PPT 四头 · 100 轮权重"]
    PPT -->|固定裁除 P5| Static["静态 P2–P4"]
    PPT -->|P3 查询选择 P2 位置| Sparse["动态 P2 分块"]
    Sparse --> Quota["排序与配额 · B10、C20、跨图分配"]
    Sparse --> Runtime["执行链路 · 补齐、预处理、后处理"]
```

[网络结构图](docs/architecture.md) · [三篇论文与分块实现](docs/optimization-results.md#论文思想与项目实现) · [A–F 组查询训练](docs/query-budget-results.md) · [G–M 与新配额测试](docs/query-budget-followup.md)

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

## 同机延迟对照

以下四种路径取自同一轮 RTX 2080 Ti 历史基准。使用 VisDrone test-dev 全部 1,610 张图、640 输入、FP32、batch 1、每图最多 500 框。延迟从内存图像预处理计到预测框回传。

| 对照 | 路径 | AP50–95 | AP<sub>S</sub> | P50 | P95 |
| --- | --- | ---: | ---: | ---: | ---: |
| 静态裁剪 | PPT 四头＋20 轮 | 14.18% | 6.21% | 5.54 ms | 6.22 ms |
| 静态裁剪 | **P2–P4 三头＋20 轮** | **14.19%** | **6.22%** | **5.10 ms** | **5.77 ms** |
| 同掩码 | 稠密计算后筛选 | 14.14% | 6.14% | 5.89 ms | 6.64 ms |
| 同掩码 | 卷积前分块（8×8 / 0.18） | 14.14% | 6.14% | 5.62 ms | 6.73 ms |

同掩码的两种路径都保留 **7,618 / 8,054** 个 P2 独有目标。最新两项改动的降幅各自相对当场基线统计，组合配置的 P95 还需实测。 [七条历史路径](results/followup/unified-test-dev.json) · [500 和 1000 框配对复测](docs/optimization-results.md#候选框上限与复训核验) · [最新执行测试](docs/runtime-results.md)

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
