# YOLO11-P2 无人机小目标检测

基于 VisDrone 的 YOLO11n 小目标检测实验：增加 P2/4 分支，对 P2 回归头进行轻量化，并探索查询头驱动的分块推理。

**已归档：五组 100 轮、seed 0 对照结果和原始正式权重；可运行的五种模型构建、训练、预测、评分和查询分块代码。**

[P2 优化路线与最新实验结果](docs/optimization-results.md)汇总了回归头压缩、P2 空间筛减及 P2–P4 三头微调，并列出了各自的精度、算量和实测延迟。

![精度与计算量对照](docs/comparison.png)

## 模型与正式结果

| 模型 | P2 回归头 | 参数量 / M | GFLOPs | AP / % | AP50 / % | AP_S / % |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| B0 | 无 P2，YOLO11n 基线 | 2.592 | 6.448 | 13.150 | 23.470 | 5.030 |
| P2 | 原始 64 通道回归头 | 2.668 | 10.380 | **14.320** | **25.660** | 6.046 |
| R32 | 32 通道普通卷积 | 2.629 | 8.375 | 14.128 | 25.461 | 6.095 |
| R32DW | 32 通道深度可分离卷积 | 2.613 | 7.578 | 14.003 | 25.500 | 6.060 |
| PPT | 分组卷积 + 深度卷积 | 2.622 | 8.037 | 14.089 | 25.466 | **6.141** |

各组使用相同的第 100 轮 `last.pt`、640 输入、seed 0、1,610 张 test-dev 图像。AP 使用项目的 VisDrone 忽略区域过滤与 COCO 类别宏平均；AP_S 按原图像素面积计算，检测上限 500。**这是单 seed 结果，不代表多次实验均值，也不是官方 VisDrone 排行榜得分。** GFLOPs 来自原实验的结构测量，不等同于实际延迟。

P2 相对 B0 的 AP 提高 1.170 个百分点。PPT 相对 P2 的 GFLOPs 减少约 22.6%，AP_S 提高 0.095 个百分点，但总体 AP 降低 0.231 个百分点。单 seed 无法判断这些小差异是否稳定。

原始 [逐组指标与训练曲线数据](results/formal/)、[完整对照 CSV](results/formal/comparison.csv)、[训练协议](results/formal/protocol.json) 均保留，可检查每个指标对应的权重 SHA-256。

[网络结构说明](docs/architecture.md) · [100 轮验证曲线](docs/training-curves.png) · [首次检查记录](results/validation.json) · [独立环境与完整性复查](results/repository-audit.json)

## 安装

使用 Python **3.9–3.13** 和独立虚拟环境；本项目锁定的 PyTorch 2.8.0 没有 Python 3.14 的 Windows wheel。已用全新 Python 3.9 环境实际安装并检查依赖。

```bash
git clone https://github.com/a416z/visdrone-yolo11-p2.git
cd visdrone-yolo11-p2
python -m venv .venv
```

Windows PowerShell 使用 `.\.venv\Scripts\Activate.ps1` 激活；Linux 使用 `source .venv/bin/activate`。激活后安装：

```bash
python -m pip install -r requirements.txt
```

需要 NVIDIA GPU 时，先安装适配驱动的 CUDA 版 PyTorch，再执行上述依赖安装。例如 [PyTorch 官方历史版本说明](https://pytorch.org/get-started/previous-versions/#v280) 中的 CUDA 12.6 构建：

```bash
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu126
```

只有 CPU 时，将训练和评分命令中的 `--device 0` 改为 `--device cpu`。

依赖固定到已验证的 Ultralytics 检出提交，避免 `Detect` 内部接口变化。正式服务器实验和本地代码验证使用不同环境，详见 [复现说明](docs/reproduction.md)。

## 快速预测

从 [v0.2.0 正式权重 Release](https://github.com/a416z/visdrone-yolo11-p2/releases/tag/v0.2.0) 下载所需权重，放到 `weights/formal/`：

| 模型 | 文件 |
| --- | --- |
| B0 | `B0_seed0_epoch100_last.pt` |
| P2 | `P2_seed0_epoch100_last.pt` |
| R32 | `R32_seed0_epoch100_last.pt` |
| R32DW | `R32DW_seed0_epoch100_last.pt` |
| PPT | `PPT_seed0_epoch100_last.pt` |

```bash
python predict.py --weights weights/formal/PPT_seed0_epoch100_last.pt --source /path/to/image.jpg --device cpu
```

五个文件均从正式训练服务器取回，SHA-256 与上表对应的归档指标逐一一致，并通过本地模型加载与前向检查。Release 附 `SHA256SUMS.txt` 和下载清单；[校验记录](results/formal-weight-validation.json) 与 [权重目录](results/weights.json) 可核对来源。预测示例采用小目标 AP 最高的 PPT；总体 AP 最高的是 P2。

需要对照正式 test-dev 指标时，使用同一原始划分和项目评分入口：

```bash
python evaluate.py --weights weights/formal/PPT_seed0_epoch100_last.pt --split /path/to/VisDrone2019-DET-test-dev --device 0
```

[v0.1.0](https://github.com/a416z/visdrone-yolo11-p2/releases/tag/v0.1.0) 继续提供六轮 R32DW 演示检测器及匹配查询头，用于下面的独立分块实验。

## 训练与评估

从 [VisDrone 官方仓库](https://github.com/VisDrone/VisDrone-Dataset) 获取原始 train、val、test-dev 数据。使用项目转换工具生成训练数据：

```bash
python -m tools.prepare_data --raw /path/to/VisDrone/raw --output /path/to/VisDrone-YOLO
```

工具会生成 `data.yaml`、复制图像并转换标签，最后核对归档数据指纹。`--output` 必须是新目录；已有转换数据可加 `--check` 只读核验。全部 6,471 张 train 和 548 张 val 的转换已与历史标签及指纹逐一核对。详细规则见 [数据说明](docs/data.md)。

训练所需的原始 [yolo11n.pt](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt) 来自 Ultralytics 的 v8.3.0 资产，下载到 `weights/yolo11n.pt`；其 SHA-256 已核对为训练入口要求的值。然后使用转换工具生成的配置训练：

```bash
python train.py --model P2 --data /path/to/VisDrone-YOLO/data.yaml --pretrained weights/yolo11n.pt --device 0
python train.py --model PPT --data /path/to/VisDrone-YOLO/data.yaml --pretrained weights/yolo11n.pt --device 0
python evaluate.py --weights runs/train/PPT_seed0/weights/last.pt --split /path/to/VisDrone2019-DET-test-dev --device 0
```

`--model` 可选 `B0 P2 R32 R32DW PPT`。R32、R32DW、PPT 在 Python 中替换 P2 回归分支，**单独加载 YAML 不会应用这些改动**。默认训练 100 轮；主对照使用 `last.pt`，而非验证集选择的 `best.pt`。

模型与初始化检查（无需数据集）：

```bash
python -m tools.check_models --pretrained weights/yolo11n.pt
```

## 查询头与分块推理（实验性）

查询头从 P3 预测可能包含小目标的位置，仅对选中的 P2 块执行分类和回归。检测输出顺序保持 **P3、P4、P5、P2**，步长为 **8、16、32、4**。P3–P5 仍提供全图预测。

```bash
python -m sparse.check_equivalence --weights weights/r32dw-6e-detector.pt --device cpu
python -m sparse.train_query --weights weights/r32dw-6e-detector.pt --dataset /path/to/VisDrone --output weights/my-query.pt --epochs 4 --batch 8 --device cuda:0
python -m sparse.evaluate bench --weights weights/r32dw-6e-detector.pt --query weights/r32dw-6e-query.pt --split /path/to/VisDrone2019-DET-val --tiles 8 --thresholds 0.18 --tile-batch 32 --device cuda:0 --output runs/sparse-bench.json
```

Release 中的查询权重与六轮检测器成对匹配；更换检测器需重新训练查询头。分块实验在 RTX 4070 Laptop 上保留了大部分 P2 独有小目标，但现有测量的 P50/P95 仍高于稠密路径，**不能宣称已经加速**。完整设置和原始记录见 [分块实验结果](docs/sparse-results.md)。

## 仓库结构

```text
configs/       模型、数据示例、统一训练参数
models/        五种模型构建与公共层初始化
evaluation/    忽略区域过滤、COCO 类别宏平均
sparse/        查询头训练、P2 分块推理、等价性检查
results/       正式 100 轮与独立短训结果，分目录存放
docs/          结构、数据、复现环境与结果图
tools/         模型及结果验证
train.py       统一训练入口
evaluate.py    项目口径评分
predict.py     图片/视频预测
```

## 许可证与来源

本项目使用 AGPL-3.0，保留 Ultralytics 原始许可证。模型基于 [Ultralytics](https://github.com/ultralytics/ultralytics)；框架运行依赖固定到 [本项目使用的检出提交](https://github.com/a416z/ultralytics-main/tree/d67aaaacd79822d93f775454ea10b9e3a272d5d3)。VisDrone 数据集需自行获取并遵守其使用条款。
