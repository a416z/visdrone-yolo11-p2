"""Train a P3 query on labeled centers while the source detector stays frozen."""

import argparse
import hashlib
import math
import random
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Dataset
from ultralytics.data.augment import LetterBox

from .query import QueryHead, focal_loss

IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
IMAGE_SIZE = 640
P3_STRIDE = 8


def training_paths(source: Path):
    if source.is_file():
        config = yaml.safe_load(source.read_text(encoding="utf-8"))
        root = source.parent / Path(config.get("path", "."))
        train = config.get("train", "images/train")
        if not isinstance(train, str):
            raise ValueError("Expected a training image directory in the YOLO YAML.")
        images = (root / train).resolve()
        parts = list(images.parts)
        if "images" not in parts:
            raise ValueError(f"Expected an images directory in the YOLO training path: {images}")
        reverse_offset = parts[::-1].index("images")
        parts[len(parts) - 1 - reverse_offset] = "labels"
        return images, Path(*parts), False

    root = source.resolve()
    if (root / "images/train").is_dir():
        return root / "images/train", root / "labels/train", False
    for split in (root / "VisDrone2019-DET-train", root / "raw/VisDrone2019-DET-train", root):
        if (split / "annotations").is_dir():
            return split / "images", split / "annotations", True
    raise ValueError(f"No YOLO or original VisDrone training split under {source}")


def read_boxes(path: Path, width: int, height: int, raw: bool):
    if not path.is_file() and not raw:
        # YOLO represents negative images with missing or empty label files.
        return []
    boxes = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        if raw:
            x, y, w, h, valid, category, *_ = map(float, line.strip().rstrip(",").split(","))
            if valid > 0 and 1 <= category <= 10:
                boxes.append((x + w / 2, y + h / 2, w, h))
        else:
            _, cx, cy, w, h = map(float, line.split())
            boxes.append((cx * width, cy * height, w * width, h * height))
    return boxes


def target_heatmap(boxes, width, height, small_side, radius):
    ratio = IMAGE_SIZE / max(width, height)
    left = round((IMAGE_SIZE - round(width * ratio)) / 2 - 0.1)
    top = round((IMAGE_SIZE - round(height * ratio)) / 2 - 0.1)
    cells = IMAGE_SIZE // P3_STRIDE
    target = np.zeros((1, cells, cells), dtype=np.float32)
    offsets = [
        (dy, dx)
        for dy in range(-radius, radius + 1)
        for dx in range(-radius, radius + 1)
        if dy * dy + dx * dx <= radius * radius
    ]
    for cx, cy, box_width, box_height in boxes:
        if min(box_width, box_height) <= 0 or math.sqrt(box_width * box_height) * ratio > small_side:
            continue
        row = math.floor((cy * ratio + top) / P3_STRIDE)
        col = math.floor((cx * ratio + left) / P3_STRIDE)
        for dy, dx in offsets:
            y, x = row + dy, col + dx
            if 0 <= y < cells and 0 <= x < cells:
                target[0, y, x] = 1
    return target


class QueryTrainingSet(Dataset):
    def __init__(self, source, small_side, radius, limit, seed):
        images, self.labels, self.raw = training_paths(source)
        if not self.labels.is_dir():
            raise FileNotFoundError(f"Missing training annotations directory: {self.labels}")
        self.images = sorted(path for path in images.glob("*") if path.suffix.lower() in IMAGE_SUFFIXES)
        if not self.images:
            raise FileNotFoundError(f"No training images in {images}")
        if 0 < limit < len(self.images):
            self.images = random.Random(seed).sample(self.images, limit)
        self.letterbox = LetterBox(new_shape=(IMAGE_SIZE, IMAGE_SIZE), auto=False)
        self.small_side = small_side
        self.radius = radius

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        path = self.images[index]
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Could not read training image: {path}")
        height, width = image.shape[:2]
        boxes = read_boxes(self.labels / (path.stem + ".txt"), width, height, self.raw)
        target = target_heatmap(boxes, width, height, self.small_side, self.radius)
        image = self.letterbox(image=image)[:, :, ::-1].transpose(2, 0, 1)
        return torch.from_numpy(np.ascontiguousarray(image)), torch.from_numpy(target)


def frozen_p3(detector, images):
    from .sparse_p2 import p3_features

    with torch.no_grad():
        feature = p3_features(detector, images)
    # A feature returned by an inference-mode detector needs ordinary storage for backward.
    return feature.clone() if feature.is_inference() else feature


def run(args):
    from .sparse_p2 import load_detector

    if args.batch < 1 or args.epochs < 1 or args.limit < 0 or args.radius < 0 or args.small_side <= 0:
        raise ValueError("Use positive epochs, batch size and object size, and a nonnegative limit and radius.")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(f"cuda:{args.device}" if args.device.isdecimal() else args.device)
    detector = load_detector(args.weights, device).eval().requires_grad_(False)
    dataset = QueryTrainingSet(args.dataset, args.small_side, args.radius, args.limit, args.seed)
    loader = DataLoader(
        dataset,
        batch_size=args.batch,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        generator=torch.Generator().manual_seed(args.seed),
    )
    sample, _ = dataset[0]
    in_channels = frozen_p3(detector, sample[None].to(device).float().div_(255)).shape[1]
    query = QueryHead(in_channels).to(device)
    optimizer = torch.optim.AdamW(query.parameters(), lr=args.lr)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + ".tmp")
    losses = []
    checkpoint = dict(
        version=1,
        detector_sha256=hashlib.sha256(args.weights.read_bytes()).hexdigest(),
        in_channels=in_channels,
        image_size=IMAGE_SIZE,
        stride=P3_STRIDE,
        small_side=args.small_side,
        radius=args.radius,
        seed=args.seed,
        train_images=len(dataset),
    )
    for epoch in range(1, args.epochs + 1):
        loss_sum = positive_count = total_count = 0
        for images, target in loader:
            images = images.to(device, non_blocking=True).float().div_(255)
            target = target.to(device, non_blocking=True)
            logits = query(frozen_p3(detector, images))
            loss = focal_loss(logits, target)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach())
            positive_count += int(target.sum())
            total_count += target.numel()
        losses.append(loss_sum / len(loader))
        checkpoint.update(
            epoch=epoch, state_dict=query.state_dict(), focal_loss=losses, target_fraction=positive_count / total_count
        )
        torch.save(checkpoint, temporary)
        temporary.replace(args.output)
        print(
            f"epoch {epoch}/{args.epochs} | {len(dataset)} images | focal {losses[-1]:.4f}"
            f" | positive locations {checkpoint['target_fraction']:.2%}",
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument(
        "--dataset", required=True, type=Path, help="YOLO data root, YAML, or raw VisDrone training split"
    )
    parser.add_argument("--output", required=True, type=Path, help="Destination query checkpoint (.pt)")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument(
        "--limit", type=int, default=0, help="Use a seeded subset, with 0 using the entire training split"
    )
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--small-side", type=float, default=32, help="Maximum square root of resized GT area, in pixels"
    )
    parser.add_argument("--radius", type=int, default=1, help="Radius in P3 cells around each positive center")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
