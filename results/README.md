# 实验数据归档

[项目首页](../README.md) · [最新实验报告](../docs/optimization-results.md) · [复现说明](../docs/reproduction.md)

| 数据 | 口径与入口 |
| --- | --- |
| 五组标准 100 轮 | [对照表](formal/comparison.csv) · [训练协议](formal/protocol.json) · [数据指纹](formal/dataset_manifest.json) · [逐组训练与指标](formal/) |
| PPT 正式权重复查 | [同一权重的本机 test-dev 复测](recheck/PPT_seed0-local.json) |
| 六轮 R32DW 空间筛减 | [逐门限与延迟记录](sparse/) · [试验说明](../docs/sparse-results.md) |
| PPT 融合与 P2–P4 微调 | [空间筛减和同机三头对照](../docs/optimization-results.md) |
| 权重与环境验证 | [权重目录](weights.json) · [正式权重校验](formal-weight-validation.json) · [入口检查](validation.json) · [独立环境审计](repository-audit.json) |

历史五组 test-dev 指标、六轮分块的验证集指标、20 轮微调的同机 test-dev 对照使用各自的实验设置。数据划分、设备和权重轮次见对应报告。
