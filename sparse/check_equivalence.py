"""Check native, post-mask, and tile inference at image and tile borders."""

import argparse
from pathlib import Path

import torch
from torch import nn
from ultralytics.nn.modules import Conv, DWConv

from .sparse_p2 import P2Inference, load_detector


class FixedQuery(nn.Module):
    def __init__(self, pattern):
        super().__init__()
        self.register_buffer("logits", pattern)

    def forward(self, features):
        return self.logits.expand(features.shape[0], 1, *features.shape[-2:])


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument(
        "--ppt-fixture", action="store_true", help="Use the exact PPT regression layout with randomized head weights"
    )
    args = ap.parse_args()
    torch.manual_seed(0)
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device(args.device)
    detector = load_detector(args.weights, device)
    if args.ppt_fixture:
        detector.model[-1].cv2[3] = (
            nn.Sequential(
                Conv(32, 64, 3, g=4),
                DWConv(64, 64, 3),
                Conv(64, 64, 1),
                nn.Conv2d(64, 64, 1),
            )
            .to(device)
            .eval()
        )
    runner = P2Inference(detector)
    image = torch.rand(1, 3, 640, 640, device=device)
    native, _ = runner.forward(image)
    manual, _ = runner.dense_details(image)
    torch.testing.assert_close(manual, native, rtol=1e-5, atol=1e-4)
    for tile in (8, 16):
        empty = torch.full((1, 1, 80, 80), -10.0, device=device)
        partial = empty.clone()
        partial[:, :, (0, 0, 79, 79, 20, 21), (0, 79, 0, 79, 31, 32)] = 10
        full = torch.full_like(empty, 10)
        for name, pattern in (("empty", empty), ("border/interior", partial), ("full", full)):
            query = FixedQuery(pattern)
            reference, stats = runner.forward(image, query, tile, mode="mask")
            actual, _ = runner.forward(image, query, tile, mode="sparse")
            torch.testing.assert_close(actual, reference, rtol=1e-5, atol=1e-3)
            padded, _ = runner.forward(image, query, tile, mode="sparse", batch_multiple=32)
            torch.testing.assert_close(padded, reference, rtol=1e-5, atol=1e-3)
            expected = 8400 + tile * tile * stats["active_blocks"]
            assert actual.shape == (1, 14, expected), actual.shape
            print(
                f"{tile}x{tile} {name}: {expected} predictions, max error "
                f"{(actual - reference).abs().max().item():.6g}",
                flush=True,
            )
        restored, stats = runner.forward(image, FixedQuery(partial), tile, mode="sparse", fallback=0.001)
        assert stats["fallback"]
        torch.testing.assert_close(restored, native, rtol=1e-5, atol=1e-4)


if __name__ == "__main__":
    main()
