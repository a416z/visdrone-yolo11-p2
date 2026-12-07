"""Convert original VisDrone train/val splits and check the archived dataset fingerprints."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import yaml
from PIL import Image

from evaluation.metrics import CLASSES


def yolo_labels(image, annotation):
    with Image.open(image) as source:
        width, height = source.size
    lines = []
    for line in annotation.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        x, y, w, h, valid, category, *_ = map(float, line.strip().rstrip(",").split(","))
        if valid <= 0 or not 1 <= category <= len(CLASSES):
            continue
        left, top = max(0, min(width, x)), max(0, min(height, y))
        right, bottom = max(0, min(width, x + w)), max(0, min(height, y + h))
        if right <= left or bottom <= top:
            continue
        box = ((left + right) / 2 / width, (top + bottom) / 2 / height, (right - left) / width, (bottom - top) / height)
        lines.append(f"{int(category) - 1} " + " ".join(f"{value:.8f}" for value in box))
    # The historical snapshot used 8 decimals and CRLF, including on the Linux server.
    return ("".join(line + "\r\n" for line in lines)).encode("ascii")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True, help="Parent of VisDrone2019-DET-train/ and -val/")
    parser.add_argument("--output", type=Path, required=True, help="Converted YOLO dataset directory")
    parser.add_argument(
        "--check", action="store_true", help="Read-only comparison against an existing converted dataset"
    )
    args = parser.parse_args()
    if args.output.exists() and not args.check:
        parser.error("Choose a new --output directory; use --check to validate an existing conversion")
    expected = json.loads(
        (Path(__file__).resolve().parents[1] / "results/formal/dataset_manifest.json").read_text(encoding="utf-8")
    )
    reports = {}
    for split in ("train", "val"):
        source = args.raw / f"VisDrone2019-DET-{split}"
        images = sorted((source / "images").glob("*.jpg"))
        if not images:
            parser.error(f"No JPEG images in {source / 'images'}")
        if args.check and (
            {p.name for p in (args.output / "images" / split).glob("*.jpg")} != {p.name for p in images}
            or {p.stem for p in (args.output / "labels" / split).glob("*.txt")} != {p.stem for p in images}
        ):
            raise ValueError(f"{split}: converted image/label file sets differ from the source split")
        if not args.check:
            for folder in ("images", "labels"):
                (args.output / folder / split).mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256()
        for image in images:
            content = yolo_labels(image, source / "annotations" / f"{image.stem}.txt")
            target = args.output / "labels" / split / f"{image.stem}.txt"
            if args.check:
                if target.read_bytes() != content:
                    raise ValueError(f"Converted labels differ: {target}")
                if (args.output / "images" / split / image.name).stat().st_size != image.stat().st_size:
                    raise ValueError(f"Converted image size differs: {image.name}")
            else:
                shutil.copyfile(image, args.output / "images" / split / image.name)
                target.write_bytes(content)
            digest.update(image.name.encode())
            digest.update(str(image.stat().st_size).encode())
            digest.update(content)
        reports[split] = dict(images=len(images), names_sizes_labels_sha256=digest.hexdigest())
        print(f"{split}: {len(images)} image/label pairs verified", flush=True)
    matched = all(reports[split] == expected[split] for split in reports)
    print(json.dumps(dict(splits=reports, matches_archived_snapshot=matched), indent=2))
    if not args.check:
        (args.output / "data.yaml").write_text(
            yaml.safe_dump(
                dict(
                    path=str(args.output.resolve()),
                    train="images/train",
                    val="images/val",
                    names=dict(enumerate(CLASSES)),
                )
            ),
            encoding="utf-8",
        )
    if not matched:
        raise SystemExit("Converted data differs from the archived snapshot; do not treat it as an exact reproduction")


if __name__ == "__main__":
    main()
