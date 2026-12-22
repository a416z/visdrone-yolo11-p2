"""H1/H2 R3, CUDA:0, fixed 640, batch one. One sequential caller per instance."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import torch

from phase_final import CLASSES, SIZE, YOLO, Detector, LetterBox, postprocess, read_frame

CHECKPOINTS = {
    "3f860194287fb8fccf5a87c69028b819c35eddcb88c76a6372af763f5460337c",
    "cb02f6cfe560ac5134f0dd998241de5c430d7845d03244103bf33387f2cbcd77",
}


class R3:
    prepare = Detector.prepare

    @torch.inference_mode()
    def __init__(self, weights):
        if hashlib.sha256(Path(weights).read_bytes()).hexdigest() not in CHECKPOINTS:
            raise ValueError("Expected validated H1 or H2 last.pt")
        cv2.setNumThreads(0)
        torch.set_num_threads(2)
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        self.device = torch.device("cuda:0")
        if torch.cuda.current_device() != 0:
            raise ValueError("Select CUDA device 0 before constructing R3")
        self.stream = torch.cuda.current_stream()
        self.letterbox = LetterBox(SIZE, auto=False)
        self.host = torch.empty((3, *SIZE), dtype=torch.uint8, pin_memory=True)
        self.array = self.host.numpy()
        self.buffer = torch.empty_like(self.host, device=self.device)
        self.normalized = torch.empty_like(self.buffer, dtype=torch.float32)
        self.copied = torch.cuda.Event()
        self.pending = False
        self.model = YOLO(str(weights)).model.float().to(self.device).eval().fuse(verbose=False).eval()
        layers = self.model.model
        head = layers[-1]
        if len(layers) != 24 or head.f != [16, 19, 22] or head.stride.tolist() != [8, 16, 4]:
            raise ValueError("Unexpected H architecture")
        for layer in layers[:-1]:
            layer.half()
        head.cv2.half()
        head.cv3.half()
        head.shape = None
        decode = head._inference

        def fp32_decode(pred):
            data = dict(pred, boxes=pred["boxes"].float(), scores=pred["scores"].float())
            if head.shape != pred["feats"][0].shape:
                data["feats"] = [t.float() for t in pred["feats"]]
            return decode(data)

        head._inference = fp32_decode
        self.x = torch.zeros((1, 3, *SIZE), device=self.device, dtype=torch.float16)
        stream = torch.cuda.Stream()
        stream.wait_stream(self.stream)
        with torch.cuda.stream(stream):
            for _ in range(10):
                self.model(self.x)
        torch.cuda.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.prediction = self.model(self.x)[0]
        torch.cuda.synchronize()
        head._inference = decode
        if self.prediction.dtype != torch.float32 or self.prediction.shape != (1, 14, 33600):
            raise RuntimeError("Unexpected graph output")

    @torch.inference_mode()
    def __call__(self, image):
        self.x.copy_(self.prepare(image))
        self.graph.replay()
        return postprocess(self.prediction, image.shape)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    files = (
        [args.source]
        if args.source.is_file()
        else sorted(p for p in args.source.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"})
    )
    if not files or args.output.suffix != ".jsonl":
        parser.error("Provide images and a new .jsonl output")
    model = R3(args.weights)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf8") as out:
        for path in files:
            rows = model(read_frame(path))
            boxes = [
                dict(xywh=r[:4].tolist(), score=float(r[4]), category=int(r[5]), name=CLASSES[int(r[5]) - 1])
                for r in rows
            ]
            print(json.dumps(dict(image=path.name, detections=boxes), allow_nan=False), file=out)


if __name__ == "__main__":
    main()
