# 2026-12-10 P2 查询与在线执行实验归档

本目录汇集 G–M 组、后处理和输入路径的等价优化、单查询配额，以及跨图配额的拒绝策略。各 JSON 保留源试验记录的设置、汇总及已有逐图统计。图像文件名是 VisDrone 样本标识，权重摘要用于确认使用的模型版本。本目录仅含测量记录与校验文件。

## 预算与查询

| 阶段 | 摘要 | 补充数据 |
| --- | --- | --- |
| G · 保留已命中目标的换块 | [G 摘要](g-retention.json) | [固定预算](g-fixed-budget.json) · [90% 阈值校准](g-calibration-90.json) · [在线实跑](g-online-90.json) |
| H · 跨预算边界换块 | [H 摘要](h-boundary.json) | [固定预算](h-fixed-budget.json) · [90% 阈值校准](h-calibration-90.json) · [在线实跑](h-online-90.json) |
| I · 邻域等量换块 | [I 摘要](i-neighbor.json) | [固定回放一](i0-fixed-r1.json) · [固定回放二](i0-fixed-r2.json) · [实际分块回放一](i0-actual-r1.json) · [实际分块回放二](i0-actual-r2.json) · [规则在线](i1-online.json) · [学习器在线](i2-online.json) |
| J · 逐块增益与移除风险 | [J 摘要](j-marginal.json) | [训练诊断](j-fit.json) · [验证结果](j-validation.json) |
| K · 冻结阈值的预算实跑 | [K 摘要](k-budget-sweep.json) | [校准](k-calibration.json) · [所选预算](k-selected-budget.json) · [val 精度](k-val-accuracy.json) · [val 计时](k-val-timing.json) · [test-dev 精度](k-test-dev-accuracy.json) · [test-dev 计时](k-test-dev-timing.json) |
| L · 跨图重分配 | [L 摘要](l-inter-image.json) | [利用标注的回放](l0-offline-replay.json) · [在线配额](l1-online.json) |
| M1 · 逐图等预算排序 | [M1 摘要](m1-equal-quota.json) | [test-dev 精度与目标身份](m1-accuracy.json) · [test-dev 三轮在线计时](m1-timing.json) |
| M2 · 整图配额动作 | [M2 摘要](m2-image-quota.json) | [训练与场景留出](m2-training.json) |
| M3 · 同掩码分段归因 | [M3 摘要](m3-stage-profile.json) | [test-dev 全量逐图计时](m3-per-image-profile.json) |

## 在线执行与配额复测

| 对照 | 数据 |
| --- | --- |
| 结果总览 | [运行与配额摘要](runtime-and-quota-summary.json) |
| 置信度筛选、坐标还原与后处理等价改写 | [同预测分段与三轮在线计时](postprocess-timing.json) |
| 页锁定输入缓冲、显式 uint8 传输和 tile 索引复用 | [逐项在线对照与分段](preprocess-timing.json) |
| 单查询预测 B10 预算 | [训练与留出](single-query-train.json) · [val](single-query-val.json) · [test-dev 精度](single-query-test-dev.json) · [test-dev 在线计时](single-query-timing.json) |
| 跨图配额的拒绝策略 | [留出、阈值与验证集门槛](quota-abstention.json) |

验证集有 548 张图，test-dev 有 1,610 张图。比较前可从对应记录确认数据划分、设备、计时边界以及目标参考集合；不同场次各自使用同轮配对基线。离线回放利用标注，在线评估使用推理时可得信息。M3 主机用时和 CUDA 流区间分别记录。各阶段的分位数不能相加得到在线 P95。

## 文件完整性

[`SHA256SUMS`](SHA256SUMS) 覆盖本目录的所有 JSON、说明和属性文件，可在本目录运行 `sha256sum -c SHA256SUMS` 复核。目录内的 `.gitattributes` 保留 JSON 的原始换行和字节。K 的校准文件也与实验内部保存的校准 SHA-256 一致。

发布时只调整了两份 JSON 的引用字段。L 的 `k_results` 改为本目录的 K 摘要。执行汇总中的后处理、预处理、单查询训练记录改用归档文件名，单查询权重从产物文件列表中移除，评估记录仍保留它的权重摘要。除这些引用外，JSON 测量值和元数据保持原样，其余 JSON 与源文件逐字节一致。
