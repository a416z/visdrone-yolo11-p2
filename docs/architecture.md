# 网络结构

保留 YOLO11n 原始层 0–22 的索引和连接，从 P3 neck（16 层）上采样后与 backbone P2（2 层）融合，新增 P2 输出（25 层）。

```mermaid
flowchart LR
    B2[Backbone P2 /4] --> C[Concat]
    P3[Neck P3 /8] --> U[Upsample ×2]
    U --> C
    C --> P2[C3k2: P2, 32 channels]
    P2 --> H[P2 classification + regression]
    P3 --> D[Detect: P3, P4, P5, P2]
    P4[Neck P4 /16] --> D
    P5[Neck P5 /32] --> D
    H --> D
```

P2/R32/R32DW/PPT 仅改变 P2 回归分支，其他分支及公共层的初始化保持一致。分类分支不随回归头轻量化而缩小。具体卷积布局见 [复现说明](reproduction.md)。

查询分块方案是独立推理实验：P3 → QueryHead → 块选择 → P2 局部头；仍先计算全图 P2 特征，并非跳过整个 P2 neck。查询、索引、块打包和小卷积的额外开销可能抵消计算节省。
