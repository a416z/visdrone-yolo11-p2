"""Mirror VisDrone's dropObjectsInIgr and match archived MATLAB outputs."""

import cv2
import numpy as np
from PIL import Image


def csv_rows(path):
    source = path.read_text(encoding="ascii")
    if not source.strip():
        return np.empty((0, 8), dtype=float)
    result = []
    for line in source.splitlines():
        if line.strip():
            cells = line.strip().rstrip(",").split(",")
            assert len(cells) == 8, (path, line)
            result.append([float(x) for x in cells])
    return np.asarray(result, dtype=float).reshape((-1, 8))


def outside_ignored(rows, integral, width, height):
    # MATLAB uses one-based inclusive integrals and rounds half away from zero.
    boxes = np.maximum(1, np.copysign(np.floor(np.abs(rows[:, :4]) + 0.5), rows[:, :4])).astype(int)
    x, y = np.minimum(boxes[:, 0], width), np.minimum(boxes[:, 1], height)
    w, h = boxes[:, 2], boxes[:, 3]
    x_end, y_end = np.minimum(width, x + w), np.minimum(height, y + h)
    area = integral[y, x] + integral[y_end, x_end] - integral[y, x_end] - integral[y_end, x]
    return rows[area / (w * h) < 0.5]


def clean_one(image, labels, predictions):
    with Image.open(image) as source:
        width, height = source.size
    annotations = csv_rows(labels)
    detections = csv_rows(predictions)
    ignored = annotations[:, 5] == 0
    gt = annotations[~ignored]
    if ignored.any():
        mask = np.zeros((height, width), dtype=np.uint8)
        for x, y, w, h in np.maximum(1, annotations[ignored, :4]).astype(int):
            mask[y - 1 : min(height, y + h), x - 1 : min(width, x + w)] = 1
        integral = cv2.integral(mask, sdepth=cv2.CV_32S)
        gt = outside_ignored(gt, integral, width, height)
        detections = outside_ignored(detections, integral, width, height)
    gt[:, 4] = np.where(gt[:, 4] == 0, 1, np.where(gt[:, 4] == 1, 0, gt[:, 4]))
    return dict(name=image.name, width=width, height=height, gt=gt.tolist(), det=detections.tolist())


def clean_split(raw, predictions, count):
    paths = sorted((raw / "images").glob("*.jpg"))
    assert len(paths) == count
    return [
        clean_one(path, raw / "annotations" / (path.stem + ".txt"), predictions / (path.stem + ".txt"))
        for path in paths
    ]
