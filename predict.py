"""Save annotated predictions from a trained detector."""

import argparse
from pathlib import Path

from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--project", default="runs/predict")
    args = parser.parse_args()
    for _ in YOLO(args.weights).predict(
        source=args.source,
        imgsz=640,
        conf=args.conf,
        max_det=500,
        rect=False,
        device=args.device,
        save=True,
        project=str(Path(args.project).resolve()),
        stream=True,
    ):
        pass


if __name__ == "__main__":
    main()
