# 复现与结果边界

## 已归档实验

- 正式对照：训练 6,471 张、验证 548 张、test-dev 1,610 张；五组均训练 100 轮，seed 0。
- 初始化：共同层 0–22 使用原始 YOLO11n 预训练权重，P3/P4/P5 检测头使用匹配的随机初始化。P2 检测层编号为 26，输入来自 16、19、22、25 层。
- 训练参数保存在 `configs/train.json`，历史原始协议在 `results/formal/protocol.json`。本地入口默认沿用该配方，允许显式修改训练设备、batch、轮数及 seed；改动后应视为新实验。
- 第 100 轮 `last.pt` 用于表格比较。训练 CSV 中的验证 mAP 与 `metrics.json` 的 test-dev AP 属于不同数据与评分流程。
- 只有 seed 0 完成正式五组对照；不能将原脚本曾计划的 seed 1、2 当作已完成。

## 环境记录

服务器原始协议记录 PyTorch `2.13.0+cu126`、Ultralytics `8.3.163`。这是原始元数据，保留原值，没有将它改写为本机环境；当前发布材料不足以单凭这些版本号恢复服务器的完整软件镜像。

本地可运行代码检查使用 Python 3.9.25、PyTorch 2.8.0+cu126、Torchvision 0.23.0 和 Ultralytics 8.4.184（检出提交 `d67aaaacd79822d93f775454ea10b9e3a272d5d3`）。`requirements.txt` 固定本地验证环境对应的依赖。本次代码整理验证模型结构、推理与训练入口，不重新运行五组 100 轮训练，也不承诺跨环境逐位复现历史指标。

原始预训练文件 `yolo11n.pt` 的 SHA-256：

```text
0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1
```

训练入口校验该摘要，防止不同预训练初始化影响对照。可从 Ultralytics 的 YOLO11 模型资产获取并核对，放到 `weights/yolo11n.pt`。

## 模型修改

| 版本 | P2 回归头的顺序 |
| --- | --- |
| P2 | Conv 32→64 k3，Conv 64→64 k3，Conv2d 64→64 k1 |
| R32 | Conv 32→32 k3，Conv 32→32 k3，Conv2d 32→64 k1 |
| R32DW | DWConv 32→32 k3，Conv 32→32 k1，重复一次，Conv2d 32→64 k1 |
| PPT | Conv 32→64 k3 groups=4，DWConv 64→64 k3，Conv 64→64 k1，Conv2d 64→64 k1 |

这些分支以现有 Ultralytics 模块构建，不定义需要额外反序列化注册的自定义模型类。共享构建逻辑集中在 `models/__init__.py`，训练通过 `DetectionTrainer.get_model()` 进入框架原有训练循环。

## 正式评分

使用 640、FP32、`rect=False`、batch 1、conf=0.001、NMS IoU=0.7、max_det=500。应用项目的 VisDrone ignore-region 过滤后，对十类分别进行 COCO 风格评价再取宏平均。AP_S 是原图面积不超过 32² 像素的标注，不能与查询头按缩放后面积选择目标的阈值混用。

这是项目指标口径，不替代官方 VisDrone 评价脚本。检测上限会影响密集场景：例如 PPT 在 1,270/1,610 张图上达到 500 个检测。原始 `metrics.json` 保留这一数量。

每组 `results/formal/<group>/metrics.json` 保存权重摘要；`training.csv` 保存 1–100 轮训练曲线。`comparison.csv` 将比例转为百分数便于展示，`paired_results.csv` 和原始 metrics 保持比例值。

## 权重范围

`v0.2.0` Release 提供从原训练服务器取回的五组正式第 100 轮 `last.pt`。下载时逐一核对了服务器、本地文件及归档 metrics 中的 SHA-256，五组均一致；本地还检查了参数量、检测尺度和 640 输入的有限前向输出，详见 `results/formal-weight-validation.json`。本次取回没有重跑完整 test-dev 评价，历史指标仍以原归档为准。

`v0.1.0` Release 保留六轮 R32DW 检测器及匹配查询头，用于独立短训分块实验。该查询头不能直接用于正式 100 轮检测器；更换检测权重需重新训练查询头。

## 本地检查

检查记录见 `results/validation.json`。包含真实模型结构、共同初始化、640 前向输出及保存/重载，实际短训入口检查和分块等价性检查。小样本检查仅验证代码流程，不作为正式精度或速度结果。
