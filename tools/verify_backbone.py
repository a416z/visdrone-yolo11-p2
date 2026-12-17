"""Audit archived validation results for the local H, L and J ablation, using only Python."""

import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

DATA = Path(__file__).resolve().parents[1] / "results/backbone-val"
MODELS = {g + s for g in "HLJ" for s in "12"}


def read(name):
    with (DATA / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def check(condition, context):
    if not condition:
        raise ValueError(context)


def close(value, reference, context):
    check(math.isclose(float(value), float(reference), abs_tol=1e-9), f"{context}: {value} vs {reference}")


def indexed(name, *fields):
    rows = read(name)
    result = {tuple(r[f] for f in fields): r for r in rows}
    check(len(rows) == len(result), f"Duplicate key in {name}")
    return result


def training(protocol):
    previous = {r["model"]: r for r in read("../paired-seeds/training.csv")}
    records = indexed("training.csv", "model")
    epochs = defaultdict(list)
    for r in read("epochs.csv"):
        epochs[r["model"]].append(r)
    check(set(epochs) == MODELS and len(records) == 6, "training runs")
    streams = defaultdict(set)
    for model in MODELS:
        r = records[(model,)]
        seed = model[1]
        check(r["parent"] == "B" + seed and r["seed"] == seed, model)
        check(r["parent_sha256"] == previous[r["parent"]]["last_sha256"], model)
        if model.startswith("H"):
            check(r["last_sha256"] != previous[model]["last_sha256"], "Expected a separately trained local H")
        streams[seed].add(r["stream_sha256"])
        log = epochs[model]
        check(int(r["epochs"]) == 20 and [int(t["epoch"]) for t in log] == list(range(1, 21)), model)
        check(all(math.isfinite(float(v)) for t in log for k, v in t.items() if k != "model"), model)
        val = [float(t["metrics/mAP50-95(B)"]) * 100 for t in log]
        close(val[-1], r["trainer_val_last_pct"], model)
        close(max(val), r["trainer_val_peak_pct"], model)
        check(val.index(max(val)) + 1 == int(r["peak_epoch"]), model)
        check(r["resume_after_epoch"] == {"H1": "18", "H2": "15", "J1": "9"}.get(model, ""), model)
    check(len(streams["1"]) == len(streams["2"]) == 1 and streams["1"] != streams["2"], "batch fingerprints")
    for g, optional in {"H": set(), "L": {10}, "J": {8, 10}}.items():
        keep = sorted(set(range(27)) - {20, 21, 22} - optional)
        check(protocol["parent_layer_indices"][g] == keep, g)
        for k in ("parameters", "gflops"):
            close(records[(g + "1",)][k], records[(g + "2",)][k], (g, k))
    check(protocol["detect_branch_indices_in_parent"] == [0, 1, 3], "Detect mapping")


def validation(protocol):
    scores = {m: r for (m,), r in indexed("val.csv", "model").items()}
    by_class = indexed("classes.csv", "model", "category")
    categories = {category for _, category in by_class}
    check(set(scores) == MODELS and len(by_class) == 60 and len(categories) == 10, "score matrix")
    check(
        protocol["split"] == "val" and protocol["images"] == 548 and protocol["inference"]["max_det"] == 500, "protocol"
    )
    for m, r in scores.items():
        rows = [by_class[m, c] for c in categories]
        metrics = {k for k in rows[0] if k.endswith("_pct")}
        check(len(metrics) == 20, "class metric count")
        for k in metrics:
            values = [float(t[k]) for t in rows]
            check(all(0 <= v <= 100 for v in values), (m, k))
            close(mean(values), r[k], (m, k))
        close(100 * int(r["dense_hits"]) / protocol["crowded_gt"], r["crowded_hit_rate_pct"], m)
        close(100 * int(r["at_cap"]) / protocol["images"], r["cap_rate_pct"], m)
    for g in "LJ":
        count = sum(
            all(float(by_class[g + s, c]["AP_S_pct"]) < float(by_class["H" + s, c]["AP_S_pct"]) for s in "12")
            for c in categories
        )
        print(f"{g} vs H: lower small-object AP for {count}/10 categories in both seeds")
    return scores


def compare(scores, protocol):
    rows = indexed("contrasts.csv", "contrast", "metric")
    check(len(rows) == 66, "paired differences")
    metrics = [k[:-4] for k in scores["H1"] if k.endswith("_pct")]
    check(len(metrics) == 22, "metric count")
    for contrast in ("L-H", "J-H", "J-L"):
        a, b = contrast.split("-")
        for metric in metrics:
            key = metric + "_pct"
            values = [float(scores[a + s][key]) - float(scores[b + s][key]) for s in "12"]
            row = rows[contrast, metric]
            for k, v in zip(("seed1_pp", "seed2_pp", "mean_pp", "sd_pp"), [*values, mean(values), stdev(values)]):
                close(row[k], v, (contrast, metric, k))
            if metric == "AP_S":
                print(f"{contrast} AP_S: {values[0]:+.3f}, {values[1]:+.3f} pp (mean {mean(values):+.3f})")
        if b == "H":
            for s in "12":
                failed = [
                    k for k, lower in protocol["limits_pp"].items() if float(rows[contrast, k][f"seed{s}_pp"]) < lower
                ]
                print(f"{a + s} vs H{s} below limits: {', '.join(failed) or 'none'}")


if __name__ == "__main__":
    protocol = json.loads((DATA / "protocol.json").read_bytes())
    training(protocol)
    compare(validation(protocol), protocol)
    print("Verified 120 epochs, 6 validation runs, 60 class rows and 66 paired differences.")
