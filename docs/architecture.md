# 网络结构

[项目首页](../README.md) · [实验结果](optimization-results.md)

## 检测尺度

P2–P5 表示特征图尺度。以下大小以 640×640 输入为例，括号内为 Detect 输入层号。

| 结构 | P2 / stride 4<br>160×160 | P3 / stride 8<br>80×80 | P4 / stride 16<br>40×40 | P5 / stride 32<br>20×20 | 每图预测位置 |
| --- | --- | --- | --- | --- | ---: |
| [YOLO11n 基线 B0](../configs/models/yolo11n-baseline.yaml) | — | 16 | 19 | 22 | 8,400 |
| [P2 / R32 / R32DW / PPT 四头](../configs/models/yolo11n-p2-head64.yaml) | 25 | 16 | 19 | 22 | 34,000 |
| PPT 静态三头 | 22 | 16 | 19 | — | 33,600 |

四头的 Detect 输入顺序为 `[16, 19, 22, 25]`，对应 P3、P4、P5、P2。静态三头的顺序为 `[16, 19, 22]`，对应 P3、P4、P2，其中层 22 已变为 P2 融合输出。

## P2 旁路

基线与四头共用 0–22 层的索引和连接。四头从 Neck P3 分出一条旁路，利用 Backbone P2 补充较浅层的空间信息。

```mermaid
flowchart TD
    P3["Neck P3 · 层 16 · 80×80×64"] --> UP["层 23 · 最近邻上采样 ×2"]
    B2["Backbone P2 · 层 2 · 160×160×64"] --> CAT["层 24 · 按通道拼接"]
    UP --> CAT
    CAT --> P2["层 25 · C3k2 · 160×160×32"]
    P2 --> DET["层 26 · 四尺度 Detect"]
    P3 --> DET
    P4["Neck P4 · 层 19"] --> DET
    P5["Neck P5 · 层 22"] --> DET
    classDef added fill:#dbeafe,stroke:#2563eb,color:#172554
    class UP,CAT,P2 added
```

新增的是蓝色的 23–25 层以及 Detect 的 P2 分类和回归分支。640 输入下，P2 的 25,600 个网格位置占四尺度 34,000 个位置的 **75.3%**。逐模块测算中，新增算量约 **78%** 落在回归分支。 [正式精度与算量](optimization-results.md#五组标准训练)

## P2 回归头

原 P2、R32、R32DW 和 PPT 共用同一四头拓扑，同一初始化方案。轻量版本替换 Detect 的第 4 个回归分支 `cv2[3]`，四组的分类分支 `cv3` 结构相同。

| 模型 | P2 回归分支（按执行顺序） | 相对原 P2 的整网算量 |
| --- | --- | ---: |
| 原 P2 | 3×3 Conv 32→64 → 3×3 Conv 64→64 → 1×1 输出 64→64 | 10.38 GFLOPs |
| R32 | 3×3 Conv 32→32 → 3×3 Conv 32→32 → 1×1 输出 32→64 | 8.37 GFLOPs（−19.3%） |
| R32DW | 两次「3×3 DWConv 32→32 → 1×1 Conv 32→32」→ 1×1 输出 32→64 | 7.58 GFLOPs（−27.0%） |
| PPT | 3×3 分组 Conv 32→64（4 组）→ 3×3 DWConv 64→64 → 1×1 Conv 64→64 → 1×1 输出 64→64 | 8.04 GFLOPs（−22.6%） |

四个版本的回归输出均为 64 通道，对应 4 条框边各 16 个 DFL bins。表中的 DWConv 为逐通道卷积。 [模型构建代码](../models/__init__.py) · [初始化与评分](reproduction.md)

## 静态三头

从 PPT 四头裁除专用于 P5 预测的末端 Neck（原 20–22 层）和 P5 的分类、回归头。Backbone 深层特征（层 10）仍参与自顶向下融合，P2 回归头沿用 PPT。

```mermaid
flowchart TD
    Deep["Backbone 深层特征 · 层 10"] --> Top["自顶向下融合 · 层 11–16"]
    Top --> PAN["P4 Neck · 层 17–19"]
    Top --> Side["P2 旁路 · 原 23–25 层"]
    Top --> Keep["保留 P2、P3、P4 预测"]
    PAN --> Keep
    Side --> Keep
    PAN -.-> CUT["裁去 P5 末端融合 · 原 20–22 层"]
    Deep -.-> CUT
    CUT -.-> P5["裁去 P5 分类与回归"]
    classDef removed fill:#fee2e2,stroke:#b91c1c,color:#450a0a
    class CUT,P5 removed
```

裁剪后，旧 23–25 层重编号为 20–22，Detect 从旧 26 变为 23。参数量由 **2.622 M 降至 1.882 M**，640 输入算量由 **8.04 降至 7.44 GFLOPs**。三头复制四头的保留层和检测分支权重，微调前保留尺度的前向输出通过等价检查。 [20 轮微调与同机测试](optimization-results.md#p2p4-三头的同机对照)

## 动态分块

PPT 四头的 Backbone 和 Neck 先生成全图特征。P3 查询头输出热图，分块掩码控制 P2 分类与回归卷积在哪些位置执行。P3–P5 继续进行稠密预测，P2 的全图融合仍在前向过程中执行。`8×8` 配置把 P2 网格划成 400 个块，每个选中块输出 64 个位置。 [分块推理流程](optimization-results.md#分块推理流程) · [预测位置统计](optimization-results.md#预测位置统计) · [算量与延迟](optimization-results.md#筛减与算量实测)
