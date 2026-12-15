"""Check the frozen detector against the original static path on raw VisDrone."""

import argparse
import json
import tempfile
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch
import torchvision

from evaluation.metrics import coco
from phase_final import CONF, IOU, MAX_DET, SHA256, Detector, postprocess, read_frame
from sparse.evaluate import clean, detections, match_small, percentiles
from sparse.sparse_p2 import prepare_image

SPLITS = {"val": 548, "test-dev": 1610}
WARMUP = 32


def check(detector, frame, name):
    first = prepare_image(frame, detector.device)
    second = detector.prepare(frame)
    if not torch.equal(first, second):
        raise ValueError(f"{name}: input mismatch")
    raw, optimized = detector.forward(first), detector.forward(second)
    if raw.shape != (1, 14, 33600) or not torch.equal(raw, optimized):
        raise ValueError(f"{name}: prediction mismatch")
    rows = postprocess(optimized, frame.shape)
    if not np.array_equal(detections(raw, frame.shape), rows):
        raise ValueError(f"{name}: detection mismatch")
    return rows


def accuracy(detector, paths, temporary):
    items, counts = [], []
    for i, path in enumerate(paths, 1):
        rows = check(detector, read_frame(path), path.name)
        annotation = path.parents[1] / "annotations" / (path.stem + ".txt")
        item = clean(path, annotation, rows, temporary)
        matches = match_small(item)
        counts.append((len(matches), int(matches.sum())))
        items.append(item)
        if i % 200 == 0 or i == len(paths):
            print(f"Exact parity {i}/{len(paths)}", flush=True)
    cutoff = int(np.ceil(np.percentile([n for n, _ in counts], 75)))
    crowded = [(n, k) for n, k in counts if n >= cutoff]
    total = sum(n for n, _ in crowded)
    scores, per_class = coco(items, by_size=True)
    return dict(
        exact_images=len(items),
        scores=scores,
        per_class=per_class,
        crowded=dict(
            images=len(crowded),
            min_small_gt=cutoff,
            small_recall50=sum(k for _, k in crowded) / total if total else None,
        ),
    )


def timing(detector, paths):
    def run(frame, combined):
        torch.cuda.synchronize(detector.device)
        start = perf_counter()
        if combined:
            rows = detector(frame)
        else:
            rows = detections(detector.forward(prepare_image(frame, detector.device)), frame.shape)
        torch.cuda.synchronize(detector.device)
        return rows, (perf_counter() - start) * 1000

    rounds = []
    for r in range(3):
        for i in np.linspace(0, len(paths) - 1, min(WARMUP, len(paths)), dtype=int):
            frame = read_frame(paths[i])
            run(frame, False)
            run(frame, True)
        samples = []
        for i, path in enumerate(paths):
            frame = read_frame(path)
            first = bool((i + r) % 2)
            pair = {flag: run(frame, flag) for flag in (first, not first)}
            if not np.array_equal(pair[True][0], pair[False][0]):
                raise ValueError(f"{path.name}: mismatch in timed round {r + 1}")
            samples.append(dict(image=path.name, stock=pair[False][1], final=pair[True][1]))
        stats = {k: percentiles([s[k] for s in samples]) for k in ("stock", "final")}
        print(f"Round {r + 1}: {stats}", flush=True)
        rounds.append(dict(ms=stats, samples_ms=samples))
    return rounds


def summarize(rounds):
    stats = [r["ms"] for r in rounds]
    savings = [100 * (1 - s["final"]["p95"] / s["stock"]["p95"]) for s in stats]
    p50 = {k: median(s[k]["p50"] for s in stats) for k in ("stock", "final")}
    p95 = {k: median(s[k]["p95"] for s in stats) for k in ("stock", "final")}
    return dict(
        p50_ms=p50,
        p95_ms=p95,
        p95_reduction_percent=savings,
        median_reduction_percent=median(savings),
        speed_gate=min(savings) > 0 and median(savings) >= 5 and p50["final"] <= p50["stock"],
    )


@torch.inference_mode()
def main():
    import ultralytics

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True, help="Parent of VisDrone2019-DET-{val,test-dev}")
    parser.add_argument("--limit", type=int, default=0, help="Smoke test prefix per split")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, default=Path("runs/phase-final/benchmark.json"))
    parser.add_argument("--skip-timing", action="store_true")
    args = parser.parse_args()
    if args.limit < 0 or args.output.suffix != ".json":
        parser.error("Use a nonnegative limit and a .json output")
    if not args.skip_timing and torch.device(args.device).type != "cuda":
        parser.error("Timing requires CUDA. Use --skip-timing for CPU checks.")
    splits = {}
    for name, count in SPLITS.items():
        root = args.raw / f"VisDrone2019-DET-{name}"
        files = sorted((root / "images").glob("*.jpg"))
        labels = {p.stem for p in (root / "annotations").glob("*.txt")}
        if len(files) != count or labels != {p.stem for p in files}:
            parser.error(f"Incomplete split: {root}")
        splits[name] = files[: args.limit or None]
    detector = Detector(args.device)
    device = torch.cuda.get_device_name(detector.device) if detector.device.type == "cuda" else "cpu"
    report = dict(
        device=device,
        sha256=SHA256,
        torch=str(torch.__version__),
        torchvision=torchvision.__version__,
        ultralytics=ultralytics.__version__,
        smoke=bool(args.limit),
        conf=CONF,
        iou=IOU,
        max_det=MAX_DET,
        input_size=640,
        batch=1,
        tf32=False,
        dtype="FP32",
        quality={},
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        for name, paths in splits.items():
            result = accuracy(detector, paths, Path(tmp) / "pred.txt")
            report["quality"][name] = result
            print(name, result["scores"], flush=True)
    if not args.skip_timing:
        report["warmup"] = min(WARMUP, len(splits["test-dev"]))
        report["rounds"] = timing(detector, splits["test-dev"])
        report["summary"] = summarize(report["rounds"])
        if args.limit:
            report["summary"]["speed_gate"] = None
        print(report["summary"])
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
