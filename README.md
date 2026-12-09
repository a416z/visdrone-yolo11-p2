# YOLO11-P2 无人机小目标检测

在 YOLO11n 上增加步长为 4 的 P2 检测分支，并比较轻量回归头、静态三头与查询分块在 VisDrone 上的精度、算量和单帧延迟。

[成果结论](#成果结论) · [优化路线](#优化路线) · [查询预算阶段报告](docs/query-budget-results.md) · [网络结构](docs/architecture.md) · [实验报告](docs/optimization-results.md) · [快速预测](#快速预测) · [训练与复现](docs/quickstart.md) · [权重下载](https://github.com/a416z/visdrone-yolo11-p2/releases)

## 成果结论

- **P2 提升小目标精度，PPT 回归头降低新增算量。** 原 P2 将 AP<sub>S</sub> 从 **5.03% 提到 6.05%**，PPT 在同配方中达到 **6.14%**，全网算量比原 P2 低 **22.6%**。 [五组正式结果](#五组正式结果)
- **静态三头取得最快的实测尾延迟。** 统一测速中 P95 从 **6.22 降到 5.77 ms**。500 和 1000 框配对复测中，小目标 AP 基本持平，P95 分别降低 **8.85% 和 8.09%**，AP<sub>L</sub> 低约 **0.34–0.39 个百分点**。 [配对复测与种子核验](docs/optimization-results.md#候选框上限与复训核验)
- **动态分块已验证空间冗余，紧预算下继续用 C20 作查询基线。** 初始动态查询在 test-dev 上把每图位置从 **34,000** 减到约 **11,876**。A–F 组验证中，**30,660 块**下的最佳实际结果保留 **5,260** 个 P2 独有目标，距原预算 B10 的 **5,272** 个还差 12 个。 [位置统计](docs/optimization-results.md#预测位置统计) · [A–F 组与最新实测](docs/query-budget-results.md)

## 优化路线

```mermaid
flowchart TD
    B0["YOLO11n 基线 · P3–P5"] -->|增加 stride 4 分支| P2["原 P2 · P2–P5"]
    P2 -->|分别替换 P2 回归头| Light["R32 / R32DW / PPT"]
    Light -->|以 PPT 四头为起点| PPT["PPT 四头 · 100 轮权重"]
    PPT -->|固定裁除 P5| Static["静态三头 · 保留 P2–P4"]
    PPT -->|P3 查询选择 P2 位置| Sparse["动态分块 · 保留四个尺度"]
```

| 实验 | 改动与观察 |
| --- | --- |
| [增加 P2](docs/architecture.md#p2-旁路) | 将 P3 Neck 上采样，与 Backbone P2 融合。相对 YOLO11n，AP<sub>S</sub> **+1.02 个百分点**，AR500 **+4.01 个百分点**。 |
| [轻量化回归头](docs/architecture.md#p2-回归头) | 原 P2 的新增算量约 **78%** 来自回归头。R32DW 的算量低于原 P2 **27.0%**。PPT 的 AP<sub>S</sub> 为 **6.14%**，算量低于原 P2 **22.6%**。 |
| [静态三头](docs/architecture.md#静态三头) | 去掉 P5 预测和专用末端 Neck，保留参与融合的深层 Backbone。四头与三头从同一份 PPT 末轮权重各微调 20 轮。 |
| [动态分块](docs/optimization-results.md#分块推理流程) | P3 查询热图选择 P2 块，分块卷积配合全图上下文适配器。验证集上保留 **99.15%** 的 P2 独有小目标，整网估算 **8.04 → 7.24 GFLOPs**。 |
| [查询预算优化](docs/query-budget-results.md) | 用困难正块监督改进紧预算选块。验证集 90% 档的离线换块在同样 **30,660** 块下找回 **48** 个漏检，训练后的查询头仍在验证如何保住既有命中。 |

## 五组正式结果

VisDrone2019-DET test-dev（1,610 张），640 输入。五组采用同一训练配方，均使用 seed 0、第 100 轮的 `last.pt`。AP<sub>S</sub> 按原图框面积 ≤ 1,024 px² 统计。

| 模型 | 参数量 | GFLOPs ↓ | AP50–95 ↑ | AP<sub>S</sub> ↑ | AR500 ↑ | 权重 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| YOLO11n（B0） | 2.592 M | **6.45** | 13.15% | 5.03% | 22.18% | [下载][b0] |
| 原 P2 | 2.668 M | 10.38 | **14.32%** | 6.05% | 26.19% | [下载][p2] |
| R32 | 2.629 M | 8.37 | 14.13% | 6.10% | 25.86% | [下载][r32] |
| R32DW | 2.613 M | 7.58 | 14.00% | 6.06% | 25.82% | [下载][r32dw] |
| PPT | 2.622 M | 8.04 | 14.09% | **6.14%** | **26.20%** | [下载][ppt] |

![五组模型的总 AP、小目标 AP 与 GFLOPs 对比，横轴越靠左算量越小](docs/comparison.png)

[完整指标 CSV](results/formal/comparison.csv) · [训练曲线](docs/training-curves.png) · [实验协议](results/formal/protocol.json)

## 同机延迟对照

以下四种路径取自同一轮 RTX 2080 Ti 测试。使用 VisDrone test-dev 全部 1,610 张图、640 输入、FP32、batch 1、每图最多 500 框。延迟从内存图像预处理计到预测框回传。

| 对照 | 路径 | AP50–95 | AP<sub>S</sub> | P50 | P95 |
| --- | --- | ---: | ---: | ---: | ---: |
| 静态裁剪 | PPT 四头＋20 轮 | 14.18% | 6.21% | 5.54 ms | 6.22 ms |
| 静态裁剪 | **P2–P4 三头＋20 轮** | **14.19%** | **6.22%** | **5.10 ms** | **5.77 ms** |
| 同掩码 | 稠密计算后筛选 | 14.14% | 6.14% | 5.89 ms | 6.64 ms |
| 同掩码 | 卷积前分块（8×8 / 0.18） | 14.14% | 6.14% | 5.62 ms | 6.73 ms |

三头相对四头的 P95 降低 **7.3%**，两者的 AP<sub>S</sub> 接近。分块和稠密后筛在 test-dev 都保留 **94.59%（7,618 / 8,054）** 的 P2 独有小目标，分块 P95 高 **0.09 ms**。

[七条路径完整结果](docs/optimization-results.md#统一测速) · [原始精度与延迟数据](results/followup/unified-test-dev.json) · [500 和 1000 框配对复测](docs/optimization-results.md#候选框上限与复训核验)

B10 后续同场复测中，动态分块和静态三头的 P95 分别为 **6.25 和 5.72 ms**，分别保留 **7,696 和 7,351** 个 P2 独有参考目标。 [B10 同场复测](docs/query-budget-results.md#算得更少以后尾延迟怎样变化)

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
| [网络结构](docs/architecture.md) · [结果报告](docs/optimization-results.md) | 新增与裁掉的网络层、回归头算子、精度和延迟 |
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
