"""Inference paths for the project's four-scale, non-end-to-end YOLO11 detector."""

import os
from pathlib import Path

os.environ.setdefault("YOLO_AUTOINSTALL", "false")
os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(__file__).resolve().parent / ".settings"))

import numpy as np
import torch
from torch.nn import functional as F
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox
from ultralytics.utils.tal import dist2bbox, make_anchors

from .tiles import selected_outputs

IMAGE_SIZE = 640


def load_detector(path, device):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    model = YOLO(str(path)).model.to(device).float().eval()
    head = model.model[-1]
    if list(head.stride.tolist()) != [8, 16, 32, 4] or head.end2end or len(head.cv2) != 4 or len(head.cv3) != 4:
        raise ValueError("Expected the YOLO11 Detect head ordered P3, P4, P5, P2")
    return model.fuse(verbose=False)


def prepare_image(image, device):
    image = LetterBox((IMAGE_SIZE, IMAGE_SIZE), auto=False)(image=image)
    rgb = np.ascontiguousarray(image[:, :, ::-1].transpose(2, 0, 1))
    return torch.from_numpy(rgb).to(device=device, dtype=torch.float32).div_(255).unsqueeze(0)


def _layers(model, image, stop):
    outputs = []
    for layer in model.model[: stop + 1]:
        source = layer.f
        if source != -1:
            image = (
                outputs[source]
                if isinstance(source, int)
                else [image if index == -1 else outputs[index] for index in source]
            )
        image = layer(image)
        outputs.append(image if layer.i in model.save else None)
    return outputs


def p3_features(model, image):
    index = model.model[-1].f[0]
    return _layers(model, image, index)[index]


def features(model, image, coarse_only=False):
    indices = model.model[-1].f
    if coarse_only:
        indices = indices[:3]
    outputs = _layers(model, image, max(indices))
    return [outputs[index] for index in indices]


def _dense_logits(head, maps):
    boxes = [head.cv2[i](feature).flatten(2) for i, feature in enumerate(maps)]
    scores = [head.cv3[i](feature).flatten(2) for i, feature in enumerate(maps)]
    return boxes, scores


def query_tiles(query, p3, tile, threshold):
    return pool_query(query(p3), tile).sigmoid().gt(threshold)


def _indices(mask, tile):
    return mask.repeat_interleave(tile, -2).repeat_interleave(tile, -1).flatten().nonzero().flatten()


class P2Inference:
    def __init__(self, model):
        self.model = model
        self.head = model.model[-1]
        self.grid = {}

    def _anchors(self, maps):
        key = (tuple(feature.shape[-2:] for feature in maps), maps[0].device, maps[0].dtype)
        if key not in self.grid:
            anchors, strides = make_anchors(maps, self.head.stride[: len(maps)], 0.5)
            lengths = [feature.shape[-2] * feature.shape[-1] for feature in maps]
            self.grid[key] = anchors.T.split(lengths, dim=1), strides.T.split(lengths, dim=1)
        return self.grid[key]

    def decode(self, boxes, scores, maps, indices=None):
        anchors, strides = self._anchors(maps)
        if indices is not None:
            anchors = (*anchors[:-1], anchors[-1].index_select(1, indices))
            strides = (*strides[:-1], strides[-1].index_select(1, indices))
        points = torch.cat(anchors, 1).unsqueeze(0)
        boxes = self.head.dfl(torch.cat(boxes, 2))
        boxes = dist2bbox(boxes, points, xywh=True, dim=1) * torch.cat(strides, 1)
        return torch.cat((boxes, torch.cat(scores, 2).sigmoid()), 1)

    def dense_details(self, image):
        maps = features(self.model, image)
        boxes, scores = _dense_logits(self.head, maps)
        return self.decode(boxes, scores, maps), maps

    def forward(self, image, query=None, tile=8, threshold=0.15, mode="dense", fallback=1.0, batch_multiple=1):
        if mode == "dense":
            output = self.model(image)
            return (output[0] if isinstance(output, tuple) else output), None
        if image.shape[0] != 1:
            raise ValueError("Sparse evaluation uses batch size 1")
        if mode not in {"mask", "sparse", "coarse"}:
            raise ValueError(f"Unknown inference mode {mode}")

        maps = features(self.model, image, coarse_only=mode == "coarse")
        if mode == "coarse":
            boxes, scores = _dense_logits(self.head, maps)
            return self.decode(boxes, scores, maps), None
        if query is None:
            raise ValueError("A trained P3 query head is required for masked inference")

        mask = query_tiles(query, maps[0], tile, threshold)
        count = int(mask.count_nonzero())
        total = mask.numel()
        dense_fallback = mode == "sparse" and count / total >= fallback
        stats = {"active_blocks": count, "total_blocks": total, "fallback": dense_fallback}
        if dense_fallback:
            boxes, scores = _dense_logits(self.head, maps)
            return self.decode(boxes, scores, maps), stats
        if mode == "mask":
            boxes, scores = _dense_logits(self.head, maps)
            indices = _indices(mask, tile)
            boxes[-1] = boxes[-1].index_select(2, indices)
            scores[-1] = scores[-1].index_select(2, indices)
        else:
            boxes, scores = _dense_logits(self.head, maps[:3])
            indices, p2_boxes, p2_scores = selected_outputs(
                maps[3], mask, tile, self.head.cv2[3], self.head.cv3[3], batch_multiple
            )
            boxes.append(p2_boxes)
            scores.append(p2_scores)
        return self.decode(boxes, scores, maps, indices), stats


def pool_query(scores, tile):
    if tile < 2 or tile % 2 or any(size * 2 % tile for size in scores.shape[-2:]):
        raise ValueError(f"Tile size {tile} must divide each P2 dimension and be even")
    return F.max_pool2d(scores, kernel_size=tile // 2).squeeze(1)
