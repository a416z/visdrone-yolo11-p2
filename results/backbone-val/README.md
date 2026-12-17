# 主干网络消融实验数据

[项目首页](../../README.md) · [实验报告](../../docs/backbone-ablation.md) · [模型配置](../../configs/models/ablation/) · [上一批检测尺度实验](../paired-seeds/)

**2026-12-17 · VisDrone2019-DET val · 548 张图像 · 每图最多 500 框**

H、L、J 的后缀 1 和 2 表示随机种子。本目录的 H1、H2 是本轮在同一设备上重新微调的对照，权重摘要与 [paired-seeds](../paired-seeds/training.csv) 中的 H1、H2 不同。两批实验共用 B1、B2 作为起点。本轮新增六个微调阶段，共 120 轮，不重复计入 B 的训练轮数。

## 离线复核

从仓库根目录执行下列命令。两份脚本仅依赖 Python 3.9 及以上版本的标准库。

```bash
python tools/verify_backbone.py
python tools/plot_backbone.py
```

[复核脚本](../../tools/verify_backbone.py)检查 120 条逐轮记录、六组验证集结果、60 行逐类评分以及 66 项配对差值，并按种子列出低于预设下限的指标。[绘图脚本](../../tools/plot_backbone.py)会重新生成 [结构与精度图](../../docs/backbone-val.svg) 和 [微调曲线](../../docs/backbone-training.svg)。

## 数据字典

| 文件 | 内容 |
| --- | --- |
| [protocol.json](protocol.json) | 数据划分、评测图像索引摘要、训练与推理环境、超参数、检测分支映射、四项配对下限 |
| [training.csv](training.csv) | 初始化来源、微调轮数、断点位置、参数量、GFLOPs、训练器验证集末轮与峰值、文件摘要 |
| [epochs.csv](epochs.csv) | 逐轮训练器日志，以 `model` 和 `epoch` 联合索引。训练器输出的 precision、recall 和 mAP 为 0–1 比值，`time` 为累计秒数 |
| [val.csv](val.csv) | 每组末轮权重的独立评分、密集图小目标覆盖数与达到 500 框上限的图像数 |
| [classes.csv](classes.csv) | 六个模型各十类的分尺度精度与召回，按 `model` 和 `category` 联合索引 |
| [contrasts.csv](contrasts.csv) | L − H、J − H、J − L 各 22 项指标的逐种子差值、均值和样本标准差 |

- **单位**　`_pct` 表示百分数，`_pp` 表示百分点。先按种子求差，再计算均值与样本标准差。两个种子只用于描述配对差异。各项下限采用未舍入的单种子差值判断。
- **覆盖率**　`crowded_hit_rate_pct` 等于 `100 × dense_hits / 13435`，分母为 137 张密集图像中的有效小目标总数。`cap_rate_pct` 等于 `100 × at_cap / 548`。两项计数根据归档比率和固定分母还原，并校验为整数。
- **层映射**　`parent_layer_indices` 中第 i 项给出当前第 i 层对应的 B 层号，从 0 开始。`detect_branch_indices_in_parent` 为 `[0, 1, 3]`，依次对应 P3、P4、P2。配置文件描述网络结构，微调前还需要映射同种子 B 的权重。
- **训练来源**　`parent_sha256`、`last_sha256`、`stream_sha256`、`log_sha256` 分别对应 B 权重、末轮权重、前两轮各 32 批数据流记录和单组原始日志。`resume_after_epoch` 为空表示连续训练。H1、H2、J1 的续训未恢复数据增强随机状态。
- **复核范围**　公开数据支持检查汇总统计与生成图表。未发布本轮检查点和逐框预测，因此离线复核不包含模型重评。本轮仅完成验证集筛选，没有针对 L、J 的 test-dev 评分和延迟测量。
