"""Q9 region selection and fusion. Float32 rows: x, y, w, h, score, class in original pixels."""

import numpy as np
import torch
from torchvision.ops import batched_nms, box_iou


def size(a):
    return np.sqrt(a[:, 2] * a[:, 3])


def center(a):
    return a[:, :2] + a[:, 2:4] / 2


def select(b, h, w, mode):
    a = b[(size(b) <= 32) & (b[:, 4] > 0.05)]
    u, v = center(a).T
    if mode == "quad":
        j = np.bincount((u >= w / 2).astype(int) + 2 * (v >= h / 2), minlength=4).argmax()
        return int(j % 2 * w * 0.45), int(j // 2 * h * 0.45), 0.55
    best = -1
    for r in [0.55] if mode == "slide" else [0.48, 0.55, 0.65]:
        t = np.linspace(0, 1 - r, 7)
        X, Y = np.meshgrid((t * w).astype(int), (t * h).astype(int))
        x, y = X.ravel(), Y.ravel()
        dx = (u[None, :] - x[:, None]) / w
        dy = (v[None, :] - y[:, None]) / h
        count = ((dx >= 0.025) & (dx < r - 0.025) & (dy >= 0.025) & (dy < r - 0.025)).sum(1)
        val = count * (1 / r - 1) ** 0.55
        k = val.argmax()
        if val[k] > best:
            best = val[k]
            win = (int(x[k]), int(y[k]), r)
    return win


def fuse(b, c, reg, h, w, mode):
    x, y, r = reg

    def inside(a):
        if r == 1:
            return np.ones(len(a), bool)
        u, v = center(a).T
        return (u >= x + 0.025 * w) & (v >= y + 0.025 * h) & (u < x + (r - 0.025) * w) & (v < y + (r - 0.025) * h)

    ib = inside(b)
    c = c[inside(c)]
    if mode in ["q8", "A"]:
        if mode == "A":
            ib &= size(b) < 64
            c = c[size(c) < 64]
        z = np.concatenate((b[~ib], c))
        return z[np.argsort(-z[:, 4], kind="stable")[:500]]
    # Two scores compete over the 40-80 px overlap; downweight only inside crop.
    a = b[(~ib) | (size(b) > 40)].copy()
    c = c[size(c) < 80]
    a[:, 4] *= np.where(inside(a), np.clip((size(a) - 40) / 40, 0, 1), 1)
    c[:, 4] *= np.clip((80 - size(c)) / 40, 0, 1)
    z = np.concatenate((a, c))
    boxes = torch.from_numpy(z[:, :4].copy())
    boxes[:, 2:] += boxes[:, :2]
    lab = torch.from_numpy(z[:, 5].copy())
    if mode == "C" and len(a) and len(c):
        # Agreement proxy, not a learned IoU prediction.
        m = len(a)
        iou = box_iou(boxes[:m], boxes[m:]).nan_to_num() * (lab[:m, None] == lab[None, m:])
        z[:, 4] *= 1 + 0.2 * np.r_[iou.amax(1).numpy(), iou.amax(0).numpy()] ** 2 * (1 - z[:, 4])
    keep = batched_nms(boxes, torch.from_numpy(z[:, 4].copy()), lab.long(), 0.65).numpy()
    return z[keep[z[keep, 4] > 0.001][:500]]
