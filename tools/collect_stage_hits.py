"""Pair cached 640 and Q9-D outputs by validation image and ground-truth instance.

Run as a module from the repository root. Archives use sorted JPEG order and
the original experiment's zero-based, four-digit NPZ names. Only counts leave
the evaluator, with window and spatial histograms for one dense image.
"""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from evaluation.visdrone_ignore import csv_rows, outside_ignored


def match(gt, det, threshold):
    """Small-area COCO-style matching within class, with one use per box."""
    used = np.zeros(len(gt), dtype=bool)
    for cls in np.unique(gt[:, 5]):
        idx = np.flatnonzero(gt[:, 5] == cls)
        g = gt[idx]
        d = det[det[:, 5] == cls]
        lo = np.maximum(d[:, None, :2], g[None, :, :2])
        hi = np.minimum((d[:, :2] + d[:, 2:4])[:, None], (g[:, :2] + g[:, 2:4])[None])
        inter = (hi - lo).clip(min=0).prod(2)
        union = (d[:, 2] * d[:, 3])[:, None] + (g[:, 2] * g[:, 3])[None] - inter
        iou = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
        # Keep input order on score ties. The last GT wins an exact overlap tie.
        for j in np.argsort(-d[:, 4], kind="stable"):
            candidates = np.flatnonzero((iou[j] >= threshold) & ~used[idx])[::-1]
            if len(candidates):
                used[idx[candidates[iou[j, candidates].argmax()]]] = True
    return used


def window_info(raw, win, w, h):
    a = raw[(np.sqrt(raw[:, 2] * raw[:, 3]) <= 32) & (raw[:, 4] > 0.05)]
    u, v = (a[:, :2] + a[:, 2:4] / 2).T
    x, y = np.meshgrid((np.linspace(0, 1 - 0.55, 7) * w).astype(int), (np.linspace(0, 1 - 0.55, 7) * h).astype(int))
    dx = (u - x[:, :, None]) / w
    dy = (v - y[:, :, None]) / h
    counts = ((dx >= 0.025) & (dx < 0.55 - 0.025) & (dy >= 0.025) & (dy < 0.55 - 0.025)).sum(2)
    j, i = np.unravel_index(counts.argmax(), counts.shape)
    assert (x[j, i], y[j, i], 0.55) == tuple(win)
    spatial, _, _ = np.histogram2d(v, u, bins=(18, 32), range=((0, h), (0, w)))
    assert spatial.sum() == len(a)
    return dict(
        shape=[w, h],
        candidates=len(a),
        counts=counts.tolist(),
        window=win.tolist(),
        spatial=spatial.astype(int).tolist(),
    )


def collect(args):
    paths = sorted(args.images.glob("*.jpg"))
    assert len(paths) == 548
    rows = []
    for i, p in enumerate(paths):
        with Image.open(p) as im:
            w, h = im.size
        gt = csv_rows(args.annotations / (p.stem + ".txt"))
        ignored = gt[gt[:, 5] == 0]
        integral = None
        if len(ignored):
            mask = np.zeros((h, w), np.uint8)
            for x, y, b, c in np.maximum(1, ignored[:, :4]).astype(int):
                mask[y - 1 : y + c, x - 1 : x + b] = 1
            integral = cv2.integral(mask, sdepth=cv2.CV_32S)
            gt = outside_ignored(gt, integral, w, h)
        gt = gt[(gt[:, 4] == 1) & (gt[:, 5] >= 1) & (gt[:, 5] <= 10) & (gt[:, 2] * gt[:, 3] <= 1024)]
        row = dict(index=i, small=len(gt))
        for seed in ("H1", "H2"):
            name = f"{i:04}.npz"
            with np.load(args.base / seed / name) as old, np.load(args.q9 / seed / name) as new:
                b, d = old["base"], new["D"]
                if seed == "H1" and len(gt) >= 67:
                    row["map"] = window_info(b, new["Dwin"], w, h)
            if integral is not None:
                b, d = [outside_ignored(a.astype(float), integral, w, h) for a in (b, d)]
            for t in (50, 75):
                before, after = [match(gt, a.astype(float), t / 100) for a in (b, d)]
                row[f"{seed}_{t}"] = [int(before.sum()), int((after & ~before).sum()), int((before & ~after).sum())]
        rows.append(row)
    dense = sorted((r for r in rows if r["small"] >= 67), key=lambda r: r["small"])
    assert (len(dense), sum(r["small"] for r in dense)) == (137, 13435)
    example = dense[len(dense) // 2]
    hist = dict(index=example["index"], **example["map"])
    for row in rows:
        row.pop("map", None)
    return dict(example=hist, images=rows)


def save(data, output):
    output.mkdir(exist_ok=True, parents=True)
    fields = ["H1_50", "H1_75", "H2_50", "H2_75"]
    with (output / "stage-hits.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            ["index", "small"] + [f"{field}_{name}" for field in fields for name in ("base", "gain", "loss")]
        )
        for row in data["images"]:
            writer.writerow([row["index"], row["small"]] + [v for key in fields for v in row[key]])
    hist = data["example"]
    with (output / "stage-window.json").open("w", encoding="utf8", newline="") as f:
        json.dump(hist, f)
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("images", "annotations", "base", "q9"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    save(collect(args), args.output)
