# Q9 · 全图与局部两次推理

[实验报告](../../docs/q9.md) · [诊断](../../docs/q3-q8.md) · [评分与延迟](../../results/q9-val/)

从仓库根目录运行。按项目说明安装依赖，准备与 H 检测头兼容的可信权重和 NVIDIA GPU。示例的两个文件名需替换为实际路径。评测权重来自 Q2 control 第 20 轮，见[文件摘要和环境](../../results/q9-val/env.json)。公开发行版的其他权重可能产生不同结果。

~~~python
import cv2
import torch
from experiments.q9.pipeline import Pipeline

cv2.setNumThreads(1)
torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
with torch.inference_mode():
    detector = Pipeline("H1.pt")
    image = cv2.imread("example.jpg")
    rows = detector.predict(image, "D")
~~~

传入 OpenCV BGR uint8 图像。D 固定宽高比例为原图的 55%，E 在三种尺寸间选择。返回原图像素坐标的 N×6 数组，依次为左上角 x、y、宽、高、置信度和从 1 开始的类别编号。每次最多返回 500 框，评测时另行处理 VisDrone 忽略区。

每个实例复用 CUDA Graph 和输入缓冲区，单流串行调用。初始化和预热不计入稳态延迟。仓库实现已在实验环境对 H1、H2 各 548 张验证图复核，D、E 共 2,192 次输出均与原实验缓存逐元素一致。
