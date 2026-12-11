# 实验数据归档

[项目首页](../README.md) · [文档索引](../docs/README.md) · [复现说明](../docs/reproduction.md)

## 静态三头与动态分块的合并验证

[24 张 val 图 CUDA 一致性记录](followup/2026-12-11/direct-cuda-smoke.json)包含静态三头、C20 单查询及 C20 按 B10 配额诊断组的原版与合并版通过数、权重摘要和设置。 [四路对照设计与全量口径](../docs/direct-comparison.md)

## 2026-12-10 后续实验

[实验目录与 SHA-256 校验](followup/2026-12-10/README.md)包含 G–M、C20 单查询、跨图配额校准，以及后处理、输入缓冲与索引复用的跟进数据。

| 想复核的结论 | 数据 |
| --- | --- |
| 严格预算下的排序、换块、阈值和跨图分配 | [查询与配额报告](../docs/query-budget-followup.md) · [K 实跑](followup/2026-12-10/k-budget-sweep.json) · [M1 等预算](followup/2026-12-10/m1-equal-quota.json) · [M2 配额回放](followup/2026-12-10/m2-image-quota.json) |
| 延迟花在何处，两项等价优化各自省多少 | [执行结果报告](../docs/runtime-results.md) · [M3 分段](followup/2026-12-10/m3-stage-profile.json) · [后处理逐图](followup/2026-12-10/postprocess-timing.json) · [预处理与索引逐图](followup/2026-12-10/preprocess-timing.json) |
| 单查询和跨图策略是否达到验收条件 | [结果总表](followup/2026-12-10/runtime-and-quota-summary.json) · [单查询 test-dev](followup/2026-12-10/single-query-test-dev.json) · [跨图五折](followup/2026-12-10/quota-abstention.json) |

## 基础和历史对照

| 数据 | 口径与入口 |
| --- | --- |
| 早期方案筛选 | [分辨率、P2 融合宽度、回归头、SPD 和 SAHI 摘要](followup/early-screening.json) · [口径与结论](../docs/optimization-results.md#早期方案筛选) |
| 五组标准 100 轮 | [对照表](formal/comparison.csv) · [训练协议](formal/protocol.json) · [数据指纹](formal/dataset_manifest.json) · [逐组训练与指标](formal/) |
| PPT 正式权重复查 | [同一权重的本机 test-dev 复测](recheck/PPT_seed0-local.json) |
| 六轮 R32DW 空间筛减 | [逐门限与延迟记录](sparse/) · [试验说明](../docs/sparse-results.md) |
| PPT 融合验证集，RTX 4070 Laptop | [8×8、16×16 分块精度、延迟与算量](followup/ppt-sparse-val.json) |
| PPT 四头、P2–P4 三头与 R32DW，RTX 2080 Ti | [20 轮微调与配对 test-dev 对照](followup/paired-heads-test-dev.json) |
| 七条路径统一 test-dev，RTX 2080 Ti | [精度、延迟、掩码与权重指纹](followup/unified-test-dev.json) |
| P2 空间筛减的位置账目 | [各尺度、分配置均值与整套数据累计值](followup/p2-position-counts.json) |
| A–F 查询预算与执行实测 | [固定逐图预算、实际分块、离线换块、补齐与索引复测、B10 服务器同场数据](followup/query-budget-summary.json) |
| 四头与三头后续 20 轮复训，500 与 1000 框 | [末轮摘要、逐张量核验、逐次延迟及精度](followup/paired-heads-recheck.json) · [证据口径](../docs/optimization-results.md#候选框上限与复训核验) |
| 权重与环境验证 | [权重目录](weights.json) · [正式权重校验](formal-weight-validation.json) · [入口检查](validation.json) · [独立环境审计](repository-audit.json) |

正式五组、六轮分块和后续实验使用各自的实验设置。后续 JSON 保留测量数值和权重摘要，路径统一为数据集名称。RTX 2080 Ti 的配对测试和七条路径统一测试是两场独立测量，延迟按各场次解读。 [实验说明](../docs/optimization-results.md)
