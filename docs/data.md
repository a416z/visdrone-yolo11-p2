# 数据准备

数据不纳入 Git。请从 [VisDrone 官方仓库](https://github.com/VisDrone/VisDrone-Dataset) 自行取得 VisDrone2019-DET 的 train、val、test-dev 图像及标注，并遵守其使用条款。

将原始 train、val 目录放在同一个父目录下，例如 `raw/VisDrone2019-DET-train/` 和 `raw/VisDrone2019-DET-val/`，每个目录包含 `images/` 与 `annotations/`。运行：

```bash
python -m tools.prepare_data --raw /path/to/VisDrone/raw --output /path/to/VisDrone-YOLO
```

转换工具不修改原始数据，要求输出为新目录；会复制 train/val 图像，生成 YOLO 标签及可直接传给训练入口的 `data.yaml`。已有转换结果可只读校验：

```bash
python -m tools.prepare_data --raw /path/to/VisDrone/raw --output /path/to/VisDrone-YOLO --check
```

训练使用 YOLO 格式：

```text
VisDrone-YOLO/
├── images/train/*.jpg
├── images/val/*.jpg
├── labels/train/*.txt
└── labels/val/*.txt
```

类别按官方编号 1–10 减一，顺序为 pedestrian、people、bicycle、car、van、truck、tricycle、awning-tricycle、bus、motor。忽略区域、非有效标注和非这十类目标不作为普通 YOLO 训练标签。先将框裁剪到图像边界，丢弃裁剪后的零面积框，再转换为归一化中心坐标及宽高。

为精确复现历史标签字节，工具固定保留 8 位小数并使用 CRLF 换行，无论在哪个平台运行。全部 train/val 标签已与原快照逐一比较一致。若自行使用其他转换方式，应重新记录转换配方，历史精度及文件指纹不保证相同。

转换完成后直接使用输出目录的 `data.yaml`；也可以复制 `configs/data/visdrone.example.yaml` 并将 path 改为实际绝对路径。归档的训练数据摘要见 `results/formal/dataset_manifest.json`；历史摘要按排序后的图片名、文件大小及对应标签字节累计 SHA-256。文件配对、转换结果或指纹不一致时，核验会报告失败。

评分使用原始格式，不使用转换后的 YOLO 标签：

```text
VisDrone2019-DET-test-dev/
├── images/*.jpg
└── annotations/*.txt
```

查询头训练可读取 YOLO 数据根目录/YAML，或含 images 与 annotations 的原始 train 分割目录；`sparse.evaluate` 接受原始 val 分割目录。
