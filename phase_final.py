"""Frozen PPT P2–P4 detector. One instance per sequential stream of BGR frames."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("YOLO_AUTOINSTALL", "false")
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".settings"))
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox
from ultralytics.utils import ops

from evaluation.metrics import CLASSES

WEIGHTS = ROOT / "weights/PPT-P2-P4-20.pt"
SHA256 = "2a06861efb797d7bf49749c35124717d6e2cfd7f1e651e1887f48ff7b0e4c905"
SIZE = (640, 640)
CONF, IOU, MAX_DET = 0.001, 0.7, 500


def read_frame(path):
    frame = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError(f"Unreadable image: {path}")
    return frame


def postprocess(prediction, shape):
    # Single-label, class-aware NMS. Keep original anchor order, including ties.
    scores, classes = prediction[0, 4:].max(dim=0)
    keep = (scores > CONF).nonzero(as_tuple=True)[0]
    if not keep.numel():
        return np.empty((0, 6), dtype=np.float32)
    scores = scores.index_select(0, keep)
    if keep.numel() > 30000:
        order = scores.argsort(descending=True)[:30000]
        scores = scores.index_select(0, order)
        keep = keep.index_select(0, order)
    classes = classes.index_select(0, keep).float().unsqueeze(1)
    boxes = ops.xywh2xyxy(prediction[0, :4].T.index_select(0, keep))
    rows = torch.cat((boxes, scores.unsqueeze(1), classes), dim=1)
    selected = torchvision.ops.nms(boxes + classes * 7680, rows[:, 4], IOU)[:MAX_DET]
    rows = rows.index_select(0, selected)
    rows[:, :4] = ops.scale_boxes(SIZE, rows[:, :4], shape)
    result = rows.detach().cpu().numpy()
    result[:, 2:4] -= result[:, :2]
    result[:, 5] += 1
    return result


class Detector:
    def __init__(self, device="cuda:0", weights=WEIGHTS):
        self.device = torch.device(device)
        if self.device.type not in ("cpu", "cuda"):
            raise ValueError("Select cpu or cuda:N")
        if hashlib.sha256(Path(weights).read_bytes()).hexdigest() != SHA256:
            raise ValueError("Expected the frozen 20-epoch PPT P2-P4 checkpoint")
        cv2.setNumThreads(0)
        torch.set_num_threads(2)
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        model = YOLO(str(weights)).model.to(self.device).float().eval()
        head = model.model[-1]
        if head.stride.tolist() != [8, 16, 4] or head.end2end or head.nc != 10:
            raise ValueError("Expected VisDrone P3, P4, P2 outputs")
        self.model = model.fuse(verbose=False)
        self.letterbox = LetterBox(SIZE, auto=False)
        if self.device.type == "cuda":
            self.stream = torch.cuda.current_stream(self.device)
            self.host = torch.empty((3, *SIZE), dtype=torch.uint8, pin_memory=True)
            self.array = self.host.numpy()
            self.buffer = torch.empty_like(self.host, device=self.device)
            self.normalized = torch.empty_like(self.buffer, dtype=torch.float32)
            self.copied = torch.cuda.Event()
            self.pending = False

    def prepare(self, image):
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("Expected uint8 HWC BGR input")
        rgb = self.letterbox(image=image)[:, :, ::-1].transpose(2, 0, 1)
        if self.device.type == "cpu":
            return torch.from_numpy(np.ascontiguousarray(rgb)).float().div_(255).unsqueeze(0)
        if torch.cuda.current_stream(self.device) != self.stream:
            raise RuntimeError("Use the CUDA stream that owns this detector")
        if self.pending:
            self.copied.synchronize()
        np.copyto(self.array, rgb)
        self.buffer.copy_(self.host, non_blocking=True)
        self.copied.record(self.stream)
        self.pending = True
        return self.normalized.copy_(self.buffer).div_(255).unsqueeze(0)

    def forward(self, tensor):
        result = self.model(tensor)
        return result[0] if isinstance(result, tuple) else result

    @torch.inference_mode()
    def __call__(self, image):
        """Return original-image left, top, width, height, score, VisDrone class (1–10)."""
        return postprocess(self.forward(self.prepare(image)), image.shape)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path, help="Image or directory of images")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path, default=Path("runs/phase-final/predictions.jsonl"))
    args = parser.parse_args()
    paths = (
        [args.source]
        if args.source.is_file()
        else sorted(
            p for p in args.source.iterdir() if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp")
        )
    )
    if not paths or args.output.suffix != ".jsonl":
        parser.error("Provide input images and a .jsonl output")
    detector = Detector(args.device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as output:
        for path in paths:
            rows = detector(read_frame(path))
            boxes = [
                dict(xywh=r[:4].tolist(), score=float(r[4]), category=int(r[5]), name=CLASSES[int(r[5]) - 1])
                for r in rows
            ]
            print(json.dumps(dict(image=path.name, detections=boxes), ensure_ascii=False), file=output)
    print(f"{len(paths)} images on {args.device} -> {args.output}")


if __name__ == "__main__":
    main()
