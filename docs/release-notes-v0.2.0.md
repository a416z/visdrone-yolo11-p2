# v0.2.0 — 五组正式 100 轮权重（发布草稿）

权重尚未公开上传。以下为待发布说明。

从原训练服务器取回 B0、P2、R32、R32DW、PPT 的 seed 0、第 100 轮 `last.pt`，并补齐与仓库正式对照表对应的原始权重。

| 文件 | 正式 test-dev AP / % | AP_S / % |
| --- | ---: | ---: |
| B0_seed0_epoch100_last.pt | 13.150 | 5.030 |
| P2_seed0_epoch100_last.pt | 14.320 | 6.046 |
| R32_seed0_epoch100_last.pt | 14.128 | 6.095 |
| R32DW_seed0_epoch100_last.pt | 14.003 | 6.060 |
| PPT_seed0_epoch100_last.pt | 14.089 | 6.141 |

每个文件的 SHA-256 均与对应 `results/formal/<group>/metrics.json` 完全一致。附 `SHA256SUMS.txt` 和 `download_manifest.json`，记录文件大小、组别、seed、轮数和摘要。下载后放到项目的 `weights/formal/`。

```bash
python predict.py --weights weights/formal/PPT_seed0_epoch100_last.pt --source /path/to/image.jpg --device cpu
python evaluate.py --weights weights/formal/PPT_seed0_epoch100_last.pt --split /path/to/VisDrone2019-DET-test-dev --device 0
```

五组均通过本地加载、参数量、检测尺度和 640 输入的前向检查；本次没有重新跑五组完整 test-dev 评价。历史结果仍是单 seed、项目 COCO 宏平均口径，详见 README 和复现说明。

v0.1.0 的六轮演示权重继续保留。六轮查询头与本次正式检测器不匹配，不能直接混用。
