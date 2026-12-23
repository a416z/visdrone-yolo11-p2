# Q2-C 训练模块

这里保留 H 结构上 Q2-C 的两份原始源码。SHA-256 可对照[实验协议](../../results/q2-val/protocol.json)中的 `initial_sources_sha256` 和 `C2_resume.sources_sha256`。本目录不含训练调度、权重移植和断点恢复脚本，无法一键重训。

## 接入位置

1. **平移图像和框**。在空间增强后、`DetectionTrainer.preprocess_batch` 搬运张量前，调用 `batch, moves = shift_q2.apply(batch)`。输入为 CPU 上的 `uint8` 图像（N×3×640×640）、归一化 `xywh` 框和 `batch_idx`。每张图在横纵各 ±2 像素内搜索，尽量让更多框包含步长 4、8 或 16 的网格中心，同时保留原有覆盖。空白处填 114。
2. **调整正样本归属**。仅在训练批次的 `TaskAlignedAssigner._forward` 中调用 `out, count = tal_q2c.assign(self, *args)`，向损失函数返回 `out`。保留外层 `forward` 的状态初始化和空标注处理。面积小于 1024 像素²且没有有效正样本的框，最多接收一个冲突点。原框须有至少两个有效正样本，且保留得分最高的点。候选框在该点的重叠度须达到原框的 80%。转移后重算目标和分数。

对照组和验证、推理均沿用原流程。上述接口对应训练版 Ultralytics 8.3.163，未验证其他版本或输入分辨率。

## CPU 自检

在仓库根目录启动 `python -B`，使用已安装 NumPy、PyTorch 2.8.0 和 Ultralytics 8.3.163 的环境执行以下代码。它只构造合成样本，检查平移与边界、允许转移和拒绝转移三种行为。通过时输出 `Q2-C OK`。

```python
import torch
from ultralytics.utils.tal import TaskAlignedAssigner
from experiments.q2 import shift_q2, tal_q2c

shift_q2.check()
tal = TaskAlignedAssigner(topk=2, num_classes=2)
for side, expected in [(9., 1), (8., 0)]:
    gt = torch.tensor([[[0., 0., 10., 10.], [0., 0., side, side]]])
    args = (torch.tensor([[[.9, .9], [.5, .5]]]), gt[:, [0, 0]],
            torch.tensor([[2., 2.], [6., 6.]]), torch.tensor([[[0.], [1.]]]),
            gt, torch.ones(1, 2, 1))
    original = tal(*args)
    out, count = tal_q2c.assign(tal, *args)
    assert original[4].tolist() == [[0, 0]]
    assert count == expected and out[4].tolist() == [[0, expected]]
    assert torch.equal(out[3], original[3])
    if not expected:
        torch.testing.assert_close(out, original)

print("Q2-C OK")
```
