# YOLO11-P2 无人机小目标检测

基于 VisDrone 的 YOLO11n 小目标检测实验，比较 P2 高分辨率分支、轻量回归头、查询分块和 P2–P4 三头结构。

[最新实验](#最新实验) · [P2 筛减流程](docs/optimization-results.md#分块推理流程) · [快速预测](#快速预测) · [训练与复现](docs/quickstart.md) · [权重下载](https://github.com/a416z/visdrone-yolo11-p2/releases) · [数据归档](results/README.md)

## 最新实验

### P2–P4 三头同机对照

四头和三头从同一份 PPT 权重各微调 20 轮。以下使用 **1,610 张 VisDrone test-dev 图像、RTX 2080 Ti、640 输入、FP32、batch 1**。

| 模型 | GFLOPs | AP_S | AP_L | P95 延迟 |
| --- | ---: | ---: | ---: | ---: |
| PPT 四头＋20 轮 | 8.04 | 6.21% | 33.70% | 6.92 ms |
| **P2–P4 三头＋20 轮** | **7.44** | **6.22%** | 33.31% | **6.33 ms** |
| R32DW 第 100 轮参考 | 7.58 | 6.06% | **35.17%** | 6.64 ms |

三头组较四头组的 **P95 降低 8.5%**，小目标 AP 基本持平，大目标 AP_L 下降 0.39 个百分点。AP_S 和 AP_L 按原图框面积划分，精度来自 seed 0。 [结构与同机测试](docs/optimization-results.md#p2p4-三头的同机对照)

### P2 空间筛减

用 P3 查询热图选出需要计算的 P2 区域，对选中区域打包执行卷积，并用全图上下文增强分类和回归特征。 [推理流程图](docs/optimization-results.md#分块推理流程) · [三篇论文与实现对照](docs/optimization-results.md#论文思想与项目实现)

在 548 张 VisDrone 验证图上，`8×8` 分块、`0.18` 门限平均启用 **15.66%** 的块，保留 **99.15%** 的 P2 独有小目标，整网估算算量从 **8.04 降到 7.24 GFLOPs**。RTX 4070 Laptop 同场对照的 P95 从 **19.94 增至 24.73 ms**。 [筛减与算量实测](docs/optimization-results.md#筛减与算量实测)

## 快速预测

### 安装

使用 Python **3.9–3.13**。项目已在独立 Python 3.9 环境检查安装和推理。GPU 用户可先安装与驱动匹配的 PyTorch 构建，命令见 [GPU 安装](docs/quickstart.md#gpu-安装)。

```bash
git clone https://github.com/a416z/visdrone-yolo11-p2.git
cd visdrone-yolo11-p2
python -m venv .venv
```

Windows PowerShell 运行 `.\.venv\Scripts\Activate.ps1`。Linux 运行 `source .venv/bin/activate`。激活虚拟环境后安装依赖。

```bash
python -m pip install -r requirements.txt
```

### 运行示例

从 [v0.2.0 下载示例 PPT 权重](https://github.com/a416z/visdrone-yolo11-p2/releases/download/v0.2.0/PPT_seed0_epoch100_last.pt)，放入 `weights/formal/` 后执行，结果位于 `runs/predict/` 下。将 `--device cpu` 改为 `--device 0` 可使用 GPU。

```bash
python predict.py --weights weights/formal/PPT_seed0_epoch100_last.pt --source /path/to/image.jpg --device cpu
```

[v0.2.0](https://github.com/a416z/visdrone-yolo11-p2/releases/tag/v0.2.0) 提供五组 100 轮正式权重，[v0.1.0](https://github.com/a416z/visdrone-yolo11-p2/releases/tag/v0.1.0) 提供匹配的六轮 R32DW 检测器和查询头。近期的三头微调与 PPT 融合实验见 [结果报告](docs/optimization-results.md)。

## 模型与正式结果

标准 100 轮对照中，原 P2 相对 YOLO11n 基线的 AP50–95 从 **13.15% 提高到 14.32%**，小目标 AP_S 从 **5.03% 提高到 6.05%**。PPT 回归头将原 P2 的算量从 **10.38 降至 8.04 GFLOPs**，AP_S 为 **6.14%**。 [五组完整对照](docs/optimization-results.md#五组标准训练) · [精度与算量图](docs/comparison.png) · [训练曲线](docs/training-curves.png)

## 文档与数据

| 任务 | 入口 |
| --- | --- |
| 查优化路径、精度和延迟 | [完整实验报告](docs/optimization-results.md) |
| 准备数据、正式训练与评分 | [使用指南](docs/quickstart.md#训练与评估) · [数据转换](docs/data.md) |
| 运行查询头与分块推理（实验性） | [使用指南](docs/quickstart.md#查询头与分块推理) · [六轮独立试验](docs/sparse-results.md) |
| 核对权重、原始指标与环境 | [数据归档](results/README.md) · [复现与结果边界](docs/reproduction.md) |

## 仓库结构

| 目录或文件 | 内容 |
| --- | --- |
| [`docs/`](docs/README.md) · [`results/`](results/README.md) | 文档导航、实验记录和复现依据 |
| [`configs/`](configs/) · [`models/`](models/) | 训练配置、模型结构和初始化 |
| [`evaluation/`](evaluation/) · [`sparse/`](sparse/) | VisDrone 评分、查询头和分块推理 |
| [`tools/`](tools/) | 数据转换、结构与权重检查 |
| [`train.py`](train.py) · [`evaluate.py`](evaluate.py) · [`predict.py`](predict.py) | 训练、评估、预测入口 |

## 许可证与来源

本项目使用 [AGPL-3.0](LICENSE)，保留 [Ultralytics](https://github.com/ultralytics/ultralytics) 原始许可证。运行依赖固定到 [本项目验证的 Ultralytics 提交](https://github.com/a416z/ultralytics-main/tree/d67aaaacd79822d93f775454ea10b9e3a272d5d3)。VisDrone 数据按 [官方使用条款](https://github.com/VisDrone/VisDrone-Dataset) 获取。
