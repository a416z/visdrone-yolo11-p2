# 数据准备

数据不纳入 Git。请自行取得 VisDrone2019-DET 的 train、val、test-dev 图像及标注。

训练使用 YOLO 格式：

```text
VisDrone-YOLO/
├── images/train/*.jpg
├── images/val/*.jpg
├── labels/train/*.txt
└── labels/val/*.txt
```

类别按官方编号 1–10 减一，顺序为 pedestrian、people、bicycle、car、van、truck、tricycle、awning-tricycle、bus、motor。忽略区域、非有效标注和非这十类目标不作为普通 YOLO 训练标签；框转换为归一化中心坐标及宽高。若使用不同的数据转换方式，应重新记录转换配方，历史精度不保证相同。

复制 `configs/data/visdrone.example.yaml` 为 `configs/data/visdrone.yaml`，将 path 改为实际绝对路径。归档的训练数据摘要见 `results/formal/dataset_manifest.json`；历史摘要按排序后的图片名、文件大小及对应标签字节累计 SHA-256。

评分使用原始格式，不使用转换后的 YOLO 标签：

```text
VisDrone2019-DET-test-dev/
├── images/*.jpg
└── annotations/*.txt
```

查询头训练可读取 YOLO 数据根目录/YAML，或含 images 与 annotations 的原始 train 分割目录；`sparse.evaluate` 接受原始 val 分割目录。
