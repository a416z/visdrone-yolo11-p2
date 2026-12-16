"""Recompute the paired VisDrone comparisons from public CSV files, without a GPU."""

import csv
from collections import defaultdict
from math import isclose, isfinite
from pathlib import Path
from statistics import mean, median, stdev

DATA = Path(__file__).resolve().parents[1] / "results" / "paired-seeds"
MODELS = "A1 B1 C1 D1 E1 F1 G1 H1 A2 B2 D2 G2 H2".split()
PAIRED = "D1 G1 H1 D2 G2 H2".split()


def read(name):
    with (DATA / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def check(condition, context):
    if not condition:
        raise ValueError(context)


def close(actual, expected, context):
    check(isclose(float(actual), float(expected), abs_tol=1e-9), f"{context}: {actual} vs {expected}")


def index(name, *keys):
    rows = read(name)
    by_key = {tuple(row[k] for k in keys): row for row in rows}
    check(len(rows) == len(by_key), f"Duplicate keys in {name}")
    return by_key


def training():
    stages = index("training.csv", "model")
    check(set(stages) == {(m,) for m in MODELS}, "model IDs")
    epochs = defaultdict(list)
    for name, count in (("../seed1/epochs.csv", 360), ("epochs-new.csv", 300)):
        rows = read(name)
        check(len(rows) == count, name)
        for row in rows:
            epochs[row["group"]].append(row)
    streams = defaultdict(set)
    for (model,), record in stages.items():
        rows = epochs[model]
        parent = {"D": "A", "E": "C", "F": "C", "G": "B", "H": "B"}.get(model[0])
        n = 20 if parent else 100
        check(record["parent"] == (parent + model[1] if parent else "init"), model)
        check(int(record["epochs"]) == n and int(record["cumulative"]) == (120 if parent else 100), model)
        check([float(r["epoch"]) for r in rows] == list(range(1, n + 1)), model)
        ap = [100 * float(r["metrics/mAP50-95(B)"]) for r in rows]
        close(ap[-1], record["trainer_val_final_pct"], model)
        close(max(ap), record["trainer_val_peak_pct"], model)
        close(ap.index(max(ap)) + 1, record["peak_epoch"], model)
        streams[model[1]].add(record["stream_sha256"])
    check(len(streams["1"]) == len(streams["2"]) == 1 and streams["1"] != streams["2"], "stream digests")


def accuracy():
    scores = index("metrics.csv", "split", "max_det", "model")
    changes = index("paired_deltas.csv", "split", "max_det", "contrast", "metric")
    check(len(scores) == 52 and len(changes) == 616, "score matrix")
    for split, n in (("test-dev", 1610), ("val", 548)):
        for cap in ("500", "1000"):
            batch = {m: scores[split, cap, m] for m in MODELS}
            for model, row in batch.items():
                check(int(row["images"]) == n, model)
                close(100 * int(row["dense_hits"]) / int(row["dense_gt"]), row["crowded_hit_rate_pct"], model)
            for pair in ("B-A", "D-A", "G-B", "H-B", "G-D", "H-G", "H-D"):
                a, b = pair.split("-")
                for key in batch["D1"]:
                    if not key.endswith("_pct"):
                        continue
                    r = changes[split, cap, pair, key[:-4]]
                    diffs = [float(batch[a + s][key]) - float(batch[b + s][key]) for s in "12"]
                    for field, x in zip(
                        ("seed1_pp", "seed2_pp", "mean_pp", "sd_pp"), [*diffs, mean(diffs), stdev(diffs)]
                    ):
                        close(x, r[field], (split, cap, pair, key, field))

    for pair, limits in {
        "H-G": {"AP_S": -0.05, "AP_all": -0.10, "AR_all": -0.10, "AP_L": -0.50},
        "H-D": {"AP_S": 0.80, "AP_all": 0.0, "AR_all": 0.0, "crowded_hit_rate": -0.20},
    }.items():
        for metric, minimum in limits.items():
            r = changes["test-dev", "500", pair, metric]
            check(min(float(r[k]) for k in ("seed1_pp", "seed2_pp")) >= minimum, (pair, metric))
            print(f"{pair} {metric}: {float(r['mean_pp']):+.3f} pp (SD {float(r['sd_pp']):.3f})")
    return {m: scores["test-dev", "500", m] for m in PAIRED}


def diagnostics(scores):
    dense = index("dense_images.csv", "image")
    check(len(dense) == 407 and min(int(r["gt_small"]) for r in dense.values()) >= 40, "dense subset")
    classes = index("classes.csv", "model", "category")
    truck = index("truck_precision.csv", "model", "iou")
    check(len(classes) == 60 and len(truck) == 12, "diagnostics")
    for m, score in scores.items():
        close(sum(int(r["gt_small"]) for r in dense.values()), score["dense_gt"], m)
        close(sum(int(r[m]) for r in dense.values()), score["dense_hits"], m)
        rows = [r for (model, _), r in classes.items() if model == m]
        check(len(rows) == 10 and sum(int(r["gt_large"]) for r in rows) == 2410, m)
        for k in ("AP_S_pct", "AP_all_pct", "AP_L_pct", "AP50_L_pct", "AP75_L_pct", "AR_L_pct"):
            close(mean(float(r[k.replace("AR_", "AR500_")]) for r in rows), score[k], (m, k))
        ref = classes[m, "truck"]
        for threshold, k in (("0.5", "AP50_L_pct"), ("0.75", "AP75_L_pct")):
            r = truck[m, threshold]
            tp, fp = int(r["tp"]), int(r["fp"])
            check(int(r["gt_large"]) == int(ref["gt_large"]) == 437 and tp == 219, m)
            close(100 * tp / (tp + fp), r["precision_pct"], (m, threshold))
            close(ref["AP_L_pct"], r["ap_large_pct"], m)
            close(ref[k], r["ap_at_iou_large_pct"], (m, k))
            types = ("matched_elsewhere", "same_class_iou50_below_threshold", "other_class_overlap", "no_overlap50")
            check(sum(int(r[t]) for t in types) == fp, (m, threshold))
    for r in dense.values():
        for s in "12":
            for b in "DG":
                close(int(r["H" + s]) - int(r[b + s]), r[f"H{s}_minus_{b}{s}"], r["image"])
    both = sum(all(int(r["H" + s]) > int(r["D" + s]) for s in "12") for r in dense.values())
    check(both == 374, "dense improvements")
    print(f"H > D in both seeds: {both}/{len(dense)} dense images")


def latency():
    rounds = index("p95.csv", "route", "round")
    reductions = index("p95_reductions.csv", "contrast")
    check(len(rounds) == 48 and len(reductions) == 20, "timing totals")
    for (route, _), row in rounds.items():
        q50, q95, q99 = (float(row[k]) for k in ("p50_ms", "p95_ms", "p99_ms"))
        check(int(row["n"]) == 1610 and 0 < q50 <= q95 <= q99 and isfinite(q99), route)
    for (pair,), record in reductions.items():
        a, b = pair.split(" vs ")
        gains = []
        for j in "123":
            gain = 100 * (1 - float(rounds[a, j]["p95_ms"]) / float(rounds[b, j]["p95_ms"]))
            close(gain, record[f"round{j}_pct"], (pair, j))
            gains.append(gain)
        close(median(gains), record["median_pct"], pair)
    for s in "12":
        for impl in ("00", "11"):
            pair = f"H{s}_{impl} vs G{s}_{impl}"
            reduction = float(reductions[(pair,)]["median_pct"])
            if impl == "00":
                check(reduction >= 5, pair)
            print(f"{pair}: median P95 reduction {reduction:.2f}%")


if __name__ == "__main__":
    training()
    diagnostics(accuracy())
    latency()
    print("Verified 660 epochs, 52 evaluations, 616 contrasts and 48 timing summaries.")
