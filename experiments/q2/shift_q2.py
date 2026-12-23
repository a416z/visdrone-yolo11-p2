"""Q2-A. Input is a 640x640 uint8 training image and normalized xywh after spatial augmentation."""

from itertools import product

import numpy as np
import torch

OFF = np.array(
    sorted(product(range(-2, 3), repeat=2), key=lambda p: (p[0] ** 2 + p[1] ** 2, p)),
    dtype=np.float32,
)


def choices(b):
    # Roundtrip through the normalized coordinate representation consumed by the loss.
    center = (b[None, :, :2] + OFF[:, None, :] / 640) * 640
    half = b[None, :, 2:] * 640 / 2
    lo, hi = center - half, center + half
    valid = ((lo >= 0) & (hi <= 640)).all((1, 2))
    valid[0] = True
    covered = np.zeros(lo.shape[:2], bool)
    for s in (4, 8, 16):
        # First center strictly inside at the low end; account for floating-point boundaries.
        base = np.floor(lo / s) * s + s / 2
        first = np.where(base - lo > 1e-9, base, base + s)
        covered |= ((hi - first > 1e-9) & (first > 0) & (first < 640)).all(2)
    valid &= ~((~covered) & covered[0]).any(1)
    gain = (covered & ~covered[0]).sum(1)
    k = int(np.argmax(np.where(valid, gain, -1)))
    return int(OFF[k, 0]), int(OFF[k, 1]), int(gain[k])


def move(img, b, dx, dy):
    if dx == dy == 0:
        return img, b
    out = torch.full_like(img, 114)

    def sl(d):
        return slice(max(0, d), min(640, 640 + d))

    out[:, sl(dy), sl(dx)] = img[:, sl(-dy), sl(-dx)]
    boxes = b.clone()
    boxes[:, :2] += b.new_tensor([dx, dy]) / 640
    return out, boxes


def apply(batch):
    assert batch["img"].shape[1:] == (3, 640, 640) and not batch["img"].is_cuda
    new = dict(batch, img=batch["img"].clone(), bboxes=batch["bboxes"].clone())
    records = []
    for i, x in enumerate(batch["img"]):
        mask = batch["batch_idx"].view(-1) == i
        b = batch["bboxes"][mask]
        dx, dy, n = choices(b.numpy())
        if dx or dy:
            new["img"][i], new["bboxes"][mask] = move(x, b, dx, dy)
        records.append((dx, dy, n))
    return new, records


def check():
    from ultralytics.utils.loss import xywh2xyxy
    from ultralytics.utils.tal import TaskAlignedAssigner, make_anchors

    pts, s = make_anchors(
        [torch.empty(1, 1, n, n) for n in (80, 40, 160)], [8, 16, 4], 0.5
    )
    img = torch.zeros(3, 640, 640, dtype=torch.uint8)
    img[:, 100, 180] = 255
    assert choices(np.zeros((0, 4), np.float32)) == (0, 0, 0)
    for dx, dy in OFF.astype(int).tolist():
        b = (
            torch.tensor(
                [
                    [180.0, 100.0, 1.0, 1.0],
                    [181.0, 101.0, 4.0, 3.0],
                    [180.0, 100.0, 9.0, 12.0],
                ]
            )
            / 640
        )
        moved, z = move(img, b, dx, dy)
        assert moved[:, 100 + dy, 180 + dx].eq(255).all()
        back, w = move(moved, z, -dx, -dy)
        assert torch.equal(back[:, 4:-4, 4:-4], img[:, 4:-4, 4:-4])
        assert torch.equal(z[:, 2:], b[:, 2:]) and torch.allclose(w, b, atol=1e-7)
        if dx == dy == 0:
            assert torch.equal(moved, img) and torch.equal(z, b)
    for b in (
        torch.tensor(
            [
                [180.0, 100.0, 1.0, 1.0],
                [181.0, 101.0, 4.0, 3.0],
                [180.0, 100.0, 9.0, 12.0],
            ]
        )
        / 640,
        torch.tensor(
            [[0.5, 0.5, 1.0, 1.0], [639.5, 639.5, 1.0, 1.0], [10.0, 10.0, 1.0, 1.0]]
        )
        / 640,
    ):
        dx, dy, g = choices(b.numpy())
        _, z = move(img, b, dx, dy)

        def inside(t):
            return (
                TaskAlignedAssigner.select_candidates_in_gts(
                    pts * s, xywh2xyxy(t * 640)[None]
                )
                .bool()
                .any(2)
            )

        old, new = inside(b), inside(z)
        assert not (old & ~new).any() and int((new & ~old).sum()) == g
        assert ((xywh2xyxy(z * 640) >= 0) & (xywh2xyxy(z * 640) <= 640)).all()
