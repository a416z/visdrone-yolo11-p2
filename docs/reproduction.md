# 实验复现条件与局限性

## 正样本分配、小目标损失与混合精度推理

从仓库根目录执行以下命令即可用 Python 3.9 及以上版本的标准库离线复核各组统计。

```bash
python tools/verify_backbone.py
python tools/verify_q2.py
python tools/verify_q1.py
python tools/verify_r3.py
```

[Q2-C](q2-assignment.md) 使用本轮新训练的 H1、H2。校验程序从[公开表格](../results/q2-val/)复算回放、逐类均值、配对差值和采用条件，同时核对[两个训练模块](../experiments/q2/)的源码摘要。运行 `python tools/plot_q2.py` 可重建逐类图。重新训练还需要同种子 B 权重、数据集和实验训练器，重新评分需要末轮权重或逐框预测。

[Q1](q1-nwd.md) 用同机 H 作训练对照。重训还需本地 B 权重及训练器扩展，仓库通用训练入口未启用 Q1。[R3](../results/r3-val/) 用同机 H 权重研究推理精度分配，运行模型还需该页指定权重与 CUDA 环境。验证集筛选结果和 test-dev 分开报告。

## 主干网络消融（H、L、J）

本轮重新训练对照模型 H，与 L、J 一起在 val 上评测。训练采用 Ultralytics 8.3.163，独立评分使用 8.4.184。六组均为从同种子 B 末轮权重初始化的 20 轮微调，三次续训的增强随机状态未恢复。[配对条件与限制](backbone-ablation.md#微调曲线与断点续训)

[三个模型的 YAML](../configs/models/ablation/)定义网络结构。复现初始化还需要 B1、B2 权重和[层映射](architecture.md#主干网络消融)。仓库通用训练入口没有注册 H、L、J 组别。本轮提供[离线复核与绘图](../results/backbone-val/README.md#离线复核)，无需下载权重。

## 双随机种子配对实验

[本次报告](paired-study.md)采用两个种子分别比较 A → D、B → G 和 B → H。各配对使用相同的种子和训练预算。运行 `python tools/verify_paired.py` 可用 Python 标准库复算[公开统计数据](../results/paired-seeds/)中的配对差值、密集场景覆盖率和延迟。逐框重评还需要原始预测或本次检查点，两者均未随本次报告发布。

## 八组扩展实验（seed 1）

G1 和 H1 分别从 B1 末轮权重出发，各微调 20 轮。详见[配对设计](p2-study.md)和[扩展评测数据](../results/seed1-extended/)。公开汇总数据可用于复算模型间差值。A1–H1 权重尚未发布。

## 六组配对实验（seed 1）

[配对消融实验](seed1.md)包括三组 100 个 epoch 的主训练和三组 20 个 epoch 的微调。训练脚本显式设置数据加载器的随机种子并核对数据增强结果。训练超参数、初始化检查点与环境记录见 [protocol.json](../results/seed1/protocol.json)。仓库提供[离线复核](../results/seed1/README.md)，通用训练入口未包含本轮服务器队列及数据流审计。下文的五组正式对照独立归档。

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

训练入口校验该摘要，防止不同预训练初始化影响对照。确切来源是 [Ultralytics assets v8.3.0/yolo11n.pt](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt)，其下载字节已核对符合上述摘要。放到 `weights/yolo11n.pt`。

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

`v0.2.0` Release 提供从原训练服务器取回的五组正式第 100 轮 `last.pt`。下载时逐一核对了服务器、本地文件及归档 metrics 中的 SHA-256，五组均一致；本地还检查了参数量、检测尺度和 640 输入的有限前向输出，详见 `results/formal-weight-validation.json`。权重取回时未重跑完整 test-dev 评价；后续对 PPT 的完整评价复查见下文，历史表格仍以原归档为准。

`v0.1.0` Release 保留六轮 R32DW 检测器及匹配查询头，用于独立短训分块实验。该查询头不能直接用于正式 100 轮检测器；更换检测权重需重新训练查询头。

## 本地检查

检查记录见 `results/validation.json`。包含真实模型结构、共同初始化、640 前向输出及保存/重载，实际短训入口检查和分块等价性检查。小样本检查仅验证代码流程，不作为正式精度或速度结果。

## 2026-12-10 后续实验归档

后续实验的数据集划分、图像数、模型摘要、阈值与延迟口径记录在 [分阶段报告和 JSON 目录](../results/followup/2026-12-10/README.md)。逐图精度、分段计时与在线计时独立记录。标注引导的换块、配额回放和在线策略分别报告。P2 独有参考目标的覆盖计数与整体 AP_S 分开解读。

尾延迟采用同设备、逐图交替的配对测试方法。单独评估预处理和后处理时，其他推理阶段保持基准配置。两项优化的 P95 分别统计，联合优化性能见[四种推理配置对照](direct-comparison.md)和[固定权重消融](seed1.md#推理延迟与资源消耗)。现有公开命令覆盖五组正式模型和六轮 R32DW 分块示例，新阶段发布的是实验记录与模型指纹。 [执行报告](runtime-results.md) · [查询与配额报告](query-budget-followup.md)

## 2026-12-07 追加完整性复查

在不继承已有 site-packages、清空 PYTHONPATH 的新 Python 3.9 虚拟环境中，实际执行了 `pip install -r requirements.txt` 和 `pip check`，并通过五种模型的前向、参数量及保存/重载检查。还运行了 R32DW 的两图一轮真实短训、PPT 正式权重的两图评分和单图预测。该环境安装的是 PyTorch 2.8.0 CPU 版，完整包版本记录在 [repository-audit.json](../results/repository-audit.json)。

数据转换工具对全部 6,471 张 train 和 548 张 val 逐一核对标签字节、图像/标签配对和历史指纹，均一致。原始 YOLO11n 下载地址也已实际下载并核对 SHA-256。

另在本机原有 CUDA 环境中，使用正式 PPT 权重重新评价全部 1,610 张 test-dev 图像：

| 来源 | AP / % | AP_S / % |
| --- | ---: | ---: |
| 原服务器归档 | 14.088938 | 6.140982 |
| 本机复查 | 14.103686 | 6.144208 |
| 差值 / 百分点 | +0.014748 | +0.003226 |

两次使用相同权重 SHA-256，达到 max_det=500 的图像数也同为 1,270 张。运行库和硬件不同，差异来源尚未单独隔离，不能视为逐位复现；原始对照表没有被覆盖。[本机完整指标与环境](../results/recheck/PPT_seed0-local.json) 单独保存。其余四组尚未在当前环境重跑完整 test-dev 评分。
