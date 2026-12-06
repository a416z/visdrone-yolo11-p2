"""Scan P3 query thresholds or benchmark actual sparse P2 on raw VisDrone."""

import argparse
import hashlib
import json
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision  # noqa: F401  Load the same optimized NMS path for every mode.
from ultralytics.utils import ops
from ultralytics.utils.nms import non_max_suppression

from evaluation.metrics import coco
from evaluation.visdrone_ignore import clean_one

from .query import load_query
from .sparse_p2 import P2Inference, load_detector, pool_query, prepare_image

IMG_SIZE = (640, 640)
CONF = 0.001
IOU = 0.7
MAX_DET = 500


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def detections(prediction, shape):
    boxes = non_max_suppression(prediction, CONF, IOU, max_det=MAX_DET, max_time_img=1.0, nc=10)[0]
    boxes[:, :4] = ops.scale_boxes(IMG_SIZE, boxes[:, :4], shape)
    rows = boxes.detach().cpu().numpy()
    rows[:, 2:4] -= rows[:, :2]
    rows[:, 5] += 1
    return rows


def clean(image_path, annotation_path, rows, temporary):
    suffix = np.full((len(rows), 2), -1)
    np.savetxt(temporary, np.hstack((rows, suffix)), fmt="%.10g", delimiter=",")
    return clean_one(image_path, annotation_path, temporary)


def match_small(item):
    gt = np.asarray(item["gt"], dtype=float).reshape(-1, 8)
    det = np.asarray(item["det"], dtype=float).reshape(-1, 8)
    gt = gt[(gt[:, 4] == 0) & (gt[:, 5] >= 1) & (gt[:, 5] <= 10) & (gt[:, 2] * gt[:, 3] <= 1024)]
    if not det.size:
        return np.zeros(len(gt), dtype=bool)
    intersection = np.maximum(
        0,
        np.minimum((gt[:, :2] + gt[:, 2:4])[:, None, :], det[:, :2] + det[:, 2:4])
        - np.maximum(gt[:, None, :2], det[:, :2]),
    ).prod(2)
    union = gt[:, 2:4].prod(1)[:, None] + det[:, 2:4].prod(1) - intersection
    return ((gt[:, 5, None] == det[:, 5]) & (intersection >= 0.5 * np.maximum(union, 1e-9))).any(1)


def percentiles(values):
    return dict(zip(("mean", "p50", "p95"), map(float, (np.mean(values), *np.percentile(values, [50, 95])))))


def ratio(a, b):
    return a / b if b else None


def scan(args, runner, query, images, device, temporary):
    if query is None:
        raise ValueError("scan requires --query")
    totals = {
        f"{tile}/{threshold:g}": dict(tile=tile, threshold=threshold, fractions=[], retained=0, small=0)
        for tile in args.tiles
        for threshold in args.thresholds
    }
    unique_count = small_count = dense_hits = 0
    for index, (path, annotation) in enumerate(images, 1):
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Could not read {path}")
        prediction, maps = runner.dense_details(prepare_image(image, device))
        coarse_count = sum(feature.shape[-2] * feature.shape[-1] for feature in maps[:3])
        logits = query(maps[0])
        dense = match_small(clean(path, annotation, detections(prediction, image.shape), temporary))
        coarse = match_small(
            clean(path, annotation, detections(prediction[:, :, :coarse_count], image.shape), temporary)
        )
        unique = dense & ~coarse
        unique_count += int(unique.sum())
        dense_hits += int(dense.sum())
        small_count += len(dense)
        for tile in args.tiles:
            peaks = pool_query(logits, tile).sigmoid()
            for threshold in args.thresholds:
                stats = totals[f"{tile}/{threshold:g}"]
                blocks = peaks > threshold
                stats["fractions"].append(float(blocks.float().mean()))
                points = blocks.repeat_interleave(tile, 1).repeat_interleave(tile, 2).flatten()
                p2 = prediction[:, :, coarse_count:][:, :, points]
                selected = torch.cat((prediction[:, :, :coarse_count], p2), 2)
                hits = match_small(clean(path, annotation, detections(selected, image.shape), temporary))
                stats["retained"] += int((hits & unique).sum())
                stats["small"] += int(hits.sum())
        if index % 50 == 0 or index == len(images):
            print(f"scan {index}/{len(images)}", flush=True)
    for stats in totals.values():
        stats["block_fraction"] = percentiles(stats.pop("fractions"))
        stats["p2_only_retention"] = ratio(stats["retained"], unique_count)
        stats["small_recall50"] = ratio(stats.pop("small"), small_count)
    return dict(small_gt=small_count, dense_hits=dense_hits, p2_only_count=unique_count, settings=totals)


def timed_prediction(runner, image, device, query, args, mode):
    start = time.perf_counter()
    prepared = prepare_image(image, device)
    pred, stats = runner.forward(
        prepared, query, args.tiles[0], args.thresholds[0], mode, args.fallback, args.tile_batch
    )
    rows = detections(pred, image.shape)
    return rows, stats, (time.perf_counter() - start) * 1000


def bench(args, runner, query, images, device, temporary):
    modes = args.modes
    timings = {mode: [] for mode in modes}
    cleaned = {mode: [] for mode in modes}
    fractions = {mode: [] for mode in modes}
    fallbacks = dict.fromkeys(modes, 0)
    warm_indices = np.linspace(0, len(images) - 1, args.warmup, dtype=int)
    for i in warm_indices:
        warm_image = cv2.imread(str(images[i][0]))
        for mode in modes:
            timed_prediction(runner, warm_image, device, query, args, mode)
    for index, (path, annotation) in enumerate(images, 1):
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Could not read {path}")
        shift = index % len(modes)
        for mode in modes[shift:] + modes[:shift]:
            rows, stats, elapsed = timed_prediction(runner, image, device, query, args, mode)
            timings[mode].append(elapsed)
            if not args.timing_only:
                cleaned[mode].append(clean(path, annotation, rows, temporary))
            if stats:
                fractions[mode].append(stats["active_blocks"] / stats["total_blocks"])
                fallbacks[mode] += stats["fallback"]
        if index % 100 == 0 or index == len(images):
            print(f"bench {index}/{len(images)}", flush=True)
    dense = [match_small(item) for item in cleaned["dense"]] if cleaned.get("dense") else None
    coarse = [match_small(item) for item in cleaned["coarse"]] if cleaned.get("coarse") else None
    unique = [a & ~b for a, b in zip(dense, coarse)] if dense is not None and coarse is not None else None
    counts = np.asarray([len(item) for item in dense]) if dense is not None else None
    crowded = np.flatnonzero(counts >= np.percentile(counts, 75)) if counts is not None else []
    summary = {}
    for mode in modes:
        row = dict(latency_ms=percentiles(timings[mode]))
        if not args.timing_only:
            print(f"COCO scoring: {mode}", flush=True)
            row["metrics"], _ = coco(cleaned[mode])
        if fractions[mode]:
            row.update(block_fraction=percentiles(fractions[mode]), fallbacks=fallbacks[mode])
        if unique is not None:
            matched = [match_small(item) for item in cleaned[mode]]
            count = sum(int(item.sum()) for item in unique)
            retained = sum(int((a & b).sum()) for a, b in zip(unique, matched))
            row.update(p2_only_count=count, p2_only_retained=retained, p2_only_retention=ratio(retained, count))
            row["crowded"] = dict(
                images=len(crowded),
                min_small_gt=int(counts[crowded].min()),
                small_recall50=ratio(sum(int(matched[i].sum()) for i in crowded), int(counts[crowded].sum())),
                latency_ms=percentiles([timings[mode][i] for i in crowded]),
            )
        summary[mode] = row
    return summary


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("scan", "bench"))
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--query", type=Path)
    parser.add_argument("--split", required=True, type=Path, help="Raw VisDrone split with images/ and annotations/")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--tiles", nargs="+", type=int)
    parser.add_argument("--thresholds", nargs="+", type=float, default=[0.15])
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=("dense", "coarse", "mask", "sparse"),
        default=["dense", "coarse", "mask", "sparse"],
    )
    parser.add_argument("--fallback", type=float, default=1.0)
    parser.add_argument("--tile-batch", type=int, default=1, help="Pad each tile batch to a multiple of this size")
    parser.add_argument("--timing-only", action="store_true", help="Skip ground-truth scoring in bench")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=12)
    args = parser.parse_args()
    args.tiles = args.tiles or ([8, 16] if args.action == "scan" else [8])
    if not (
        0 < args.fallback <= 1
        and all(0 <= x <= 1 for x in args.thresholds)
        and all(x > 0 and x % 2 == 0 and 160 % x == 0 for x in args.tiles)
    ):
        parser.error("Use thresholds in [0,1], a fallback in (0,1], and even tile sizes that divide 160.")
    if args.action == "bench" and (
        len(args.thresholds) != 1 or len(set(args.modes)) != len(args.modes) or len(args.tiles) != 1
    ):
        parser.error("bench takes one tile size, one threshold, and distinct modes.")
    if args.limit < 0 or args.warmup < 0 or args.tile_batch < 1:
        parser.error("Limit and warmup must be nonnegative and tile batch must be positive.")
    if args.query is None and (args.action == "scan" or {"mask", "sparse"}.intersection(args.modes)):
        parser.error("The scan and masked modes require --query.")
    paths = sorted((args.split / "images").glob("*.jpg"))
    images = [(path, args.split / "annotations" / f"{path.stem}.txt") for path in paths[: args.limit or None]]
    if not images or not all(annotation.is_file() for _, annotation in images):
        parser.error("Expected source JPGs and matching raw VisDrone annotations.")
    device = torch.device(args.device)
    torch.backends.cudnn.allow_tf32 = False
    if device.type == "cpu":
        torch.set_num_threads(4)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    digest = sha256(args.weights)
    query = load_query(args.query, device) if args.query else None
    if args.query:
        record = torch.load(args.query, weights_only=True, map_location="cpu")
        if record["detector_sha256"] != digest:
            raise ValueError("Query weights were trained against a different detector")
    runner = P2Inference(load_detector(args.weights, device))
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temp_dir:
        run = scan if args.action == "scan" else bench
        result = run(args, runner, query, images, device, Path(temp_dir) / "pred.txt")
    report = dict(
        action=args.action,
        detector=str(args.weights.resolve()),
        detector_sha256=digest,
        query_sha256=sha256(args.query) if args.query else None,
        split=str(args.split.resolve()),
        inputs=len(images),
        device=torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        conf=CONF,
        iou=IOU,
        max_det=MAX_DET,
        tiles=args.tiles,
        thresholds=args.thresholds,
        dense_fallback=args.fallback,
        tile_batch_multiple=args.tile_batch,
        timing_only=args.timing_only,
        warmup=args.warmup,
        result=result,
    )
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(args.output, flush=True)


if __name__ == "__main__":
    main()
