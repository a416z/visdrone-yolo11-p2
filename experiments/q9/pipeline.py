"""Single-stream CUDA inference. Construct and run inside torch.inference_mode()."""

import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox

from sparse import evaluate as ev

from .fusion import fuse, select


class Pipeline:
    def __init__(self, run):
        self.net = YOLO(str(run)).model.float().eval().cuda().fuse(verbose=False).eval()
        self.buf = torch.empty((640, 640, 3), dtype=torch.uint8, pin_memory=True)
        self.arr = self.buf.numpy()
        self.gpu = torch.zeros_like(self.buf, device="cuda")
        self.lb = LetterBox((640, 640), auto=False)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(8):
                self.forward()
        torch.cuda.current_stream().wait_stream(s)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.y = self.forward()

    def forward(self):
        x = self.gpu.permute(2, 0, 1).flip(0).contiguous().float().div_(255)[None]
        return self.net(x)[0]

    def infer(self, im):
        np.copyto(self.arr, self.lb(image=im))
        self.gpu.copy_(self.buf, non_blocking=True)
        self.graph.replay()
        return ev.detections(self.y, im.shape)

    def predict(self, im, k):
        if k not in ("D", "E"):
            raise ValueError("Expected D or E")
        h, w = im.shape[:2]
        b = self.infer(im)
        win = select(b, h, w, "slide" if k == "D" else "adaptive")
        x, y, r = win
        c = self.infer(im[y : y + round(h * r), x : x + round(w * r)])
        c[:, :2] += [x, y]
        return fuse(b, c, win, h, w, "B")
