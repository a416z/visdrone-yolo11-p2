"""Score a checkpoint on raw VisDrone using the archived project's evaluation protocol."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

from ultralytics import YOLO

from evaluation.metrics import coco
from evaluation.visdrone_ignore import clean_one


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--split", required=True, type=Path, help="Raw split containing images/ and annotations/")
    parser.add_argument("--device", default="0")
    parser.add_argument("--output", type=Path, default=Path("runs/evaluation/metrics.json"))
    parser.add_argument("--limit", type=int, default=0, help="Smoke check only; 0 evaluates the entire split")
    args = parser.parse_args()
    paths = sorted((args.split / "images").glob("*.jpg"))
    if args.limit < 0 or not paths:
        parser.error("Use a nonnegative --limit and a split with JPEG images")
    if args.limit:
        paths = paths[: args.limit]
    model = YOLO(str(args.weights))
    cleaned = []
    capped = 0
    settings = dict(
        imgsz=640,
        batch=1,
        rect=False,
        conf=0.001,
        iou=0.7,
        max_det=500,
        device=args.device,
        quantize=None,
        agnostic_nms=False,
        augment=False,
        verbose=False,
        save=False,
    )
    with tempfile.TemporaryDirectory() as temporary:
        prediction = Path(temporary) / "prediction.txt"
        for index, path in enumerate(paths, 1):
            boxes = model.predict(str(path), **settings)[0].boxes
            rows = [
                (x1, y1, x2 - x1, y2 - y1, score, int(category) + 1, -1, -1)
                for (x1, y1, x2, y2), score, category in zip(
                    boxes.xyxy.cpu().tolist(), boxes.conf.cpu().tolist(), boxes.cls.cpu().tolist()
                )
            ]
            rows.sort(key=lambda row: (-row[4], row[5], *row[:4]))
            capped += len(rows) == 500
            prediction.write_text("".join(",".join(map(str, row)) + "\n" for row in rows), encoding="ascii")
            cleaned.append(clean_one(path, args.split / "annotations" / f"{path.stem}.txt", prediction))
            if index % 100 == 0 or index == len(paths):
                print(f"Scored {index}/{len(paths)} images", flush=True)
    metrics, per_class = coco(cleaned)
    report = dict(
        weights_sha256=hashlib.sha256(args.weights.read_bytes()).hexdigest(),
        images=len(paths),
        images_at_max_det=capped,
        smoke=bool(args.limit),
        settings=settings,
        metrics=metrics,
        per_class=per_class,
        evaluation="COCO macro after VisDrone ignore filtering; original-pixel AP_S; max_det=500",
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
