# 安装、训练与评估

[项目首页](../README.md) · [文档索引](README.md) · [主干消融](backbone-ablation.md) · [历史实验](optimization-results.md) · [双随机种子结果](paired-study.md) · [八组实验](p2-study.md) · [首批六组复核](seed1.md)

## GPU 安装

按 [README 安装步骤](../README.md#快速预测) 创建并激活虚拟环境。使用 NVIDIA GPU 时，先按 [PyTorch 的对应版本说明](https://pytorch.org/get-started/previous-versions/#v280) 安装适配驱动的 PyTorch 构建，再安装本项目依赖。下面的命令使用 CUDA 12.6 构建。

```bash
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
```

CPU 用户可以直接安装 `requirements.txt`，并把下面命令中的 `--device 0` 改为 `--device cpu`。项目验证环境见 [复现说明](reproduction.md#环境记录)。

## 权重与正式评分

从 [v0.2.0](https://github.com/a416z/visdrone-yolo11-p2/releases/tag/v0.2.0) 下载所需权重，放到 `weights/formal/`。

| 模型 | 正式第 100 轮权重 |
| --- | --- |
| B0 | `B0_seed0_epoch100_last.pt` |
| P2 | `P2_seed0_epoch100_last.pt` |
| R32 | `R32_seed0_epoch100_last.pt` |
| R32DW | `R32DW_seed0_epoch100_last.pt` |
| PPT | `PPT_seed0_epoch100_last.pt` |

Release 包含 `SHA256SUMS.txt` 和下载清单。也可用 [权重目录](../results/weights.json) 与 [校验记录](../results/formal-weight-validation.json) 核对。评分需提供包含 `images/` 与 `annotations/` 的原始 test-dev 目录。

```bash
python evaluate.py --weights weights/formal/PPT_seed0_epoch100_last.pt --split /path/to/VisDrone2019-DET-test-dev --device 0
```

示例预测的默认置信度为 `0.25`，正式评分使用 `0.001`、NMS IoU `0.7` 和每图最多 `500` 框。完整评分规则见 [正式评分口径](reproduction.md#正式评分)。

## 训练与评估

从 [VisDrone 官方仓库](https://github.com/VisDrone/VisDrone-Dataset) 获取原始数据，按 [数据说明](data.md) 组织路径。转换命令会生成训练配置并校验数据指纹，`--output` 使用一个新目录。

```bash
python -m tools.prepare_data --raw /path/to/VisDrone/raw --output /path/to/VisDrone-YOLO
```

把 [原始 YOLO11n 预训练权重](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt) 放到 `weights/yolo11n.pt`。训练入口会核对该文件的 SHA-256。

```bash
python train.py --model P2 --data /path/to/VisDrone-YOLO/data.yaml --pretrained weights/yolo11n.pt --device 0
python train.py --model PPT --data /path/to/VisDrone-YOLO/data.yaml --pretrained weights/yolo11n.pt --device 0
python evaluate.py --weights runs/train/PPT_seed0/weights/last.pt --split /path/to/VisDrone2019-DET-test-dev --device 0
```

`--model` 可选 `B0`、`P2`、`R32`、`R32DW`、`PPT`，默认训练 100 轮。R32、R32DW、PPT 的 P2 回归头通过 Python 构建入口替换。用 `last.pt` 做固定末轮对照。检查模型结构和初始化可运行 `python -m tools.check_models --pretrained weights/yolo11n.pt`，无需数据集。

## 查询头与分块推理

[v0.1.0](https://github.com/a416z/visdrone-yolo11-p2/releases/tag/v0.1.0) 提供匹配的六轮 R32DW 检测器和查询头。把两份权重放在 `weights/` 下。更换检测器后，使用对应检测器权重重新训练查询头。

```bash
python -m sparse.check_equivalence --weights weights/r32dw-6e-detector.pt --device cpu
python -m sparse.evaluate bench --weights weights/r32dw-6e-detector.pt --query weights/r32dw-6e-query.pt --split /path/to/VisDrone2019-DET-val --tiles 8 --thresholds 0.18 --tile-batch 32 --device cuda:0 --output runs/sparse-bench.json
```

用原始 VisDrone 训练集训练新的查询头。

```bash
python -m sparse.train_query --weights weights/r32dw-6e-detector.pt --dataset /path/to/VisDrone2019-DET-train --output weights/my-query.pt --epochs 4 --batch 8 --device cuda:0
```

上述入口用于 [R32DW 六轮分块试验](sparse-results.md)。PPT 融合与三头微调的训练设置、精度和速度对照见 [最新实验报告](optimization-results.md)。
