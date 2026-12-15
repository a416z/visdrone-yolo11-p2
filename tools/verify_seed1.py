"""Verify archived metrics, per-image timing and acceptance without a GPU or weights."""

import csv
import json
import math
from pathlib import Path
from statistics import mean, median

DATA = Path(__file__).resolve().parents[1] / "results/seed1"
MODELS = ("A1", "B1", "C1", "D1", "E1", "F1")


def read(name):
    with (DATA / name).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def load(name):
    return json.loads((DATA / name).read_bytes())


def check(cond, context):
    if not cond:
        raise ValueError(context)


def close(actual, expected, context):
    check(math.isclose(float(actual), float(expected), abs_tol=1e-9), f"{context}: {actual} vs {expected}")


def verify_accuracy(plan, limit):
    classes = read(f"classes-{limit}.csv")
    hits = read(f"hits-{limit}.csv")
    accuracy = read(f"accuracy-{limit}.csv")
    meta = load("predictions.json")
    check(len(accuracy) == 12 and len(classes) == 120 and len(hits) == 2158, "split totals")
    values = {}
    for split, spec in plan["splits"].items():
        n = spec["pairs"]
        rows = [r for r in hits if r["split"] == split]
        check(len(rows) == len({r["image"] for r in rows}) == n, split)
        crowd = [r for r in rows if int(r["gt_small"]) >= plan["metrics"]["crowded_min_small_gt"][split]]
        check(len(crowd) == {"val": 137, "test-dev": 407}[split], "crowded count")
        for model in MODELS:
            key = f"{split}_{model}"
            record = meta[key]
            check(record["images"] == n, key)
            subset = [r for r in classes if r["split"] == split and r["model"] == model]
            check(len({r["category"] for r in subset}) == 10, key)
            (row,) = [r for r in accuracy if r["split"] == split and r["model"] == model]
            scores = {k: float(v) for k, v in row.items() if k not in ("model", "split")}
            for metric, v in scores.items():
                if metric == "cap_rate":
                    expected = record[f"at{limit}"] / n
                elif metric == "crowded_hit_rate":
                    expected = sum(int(r[model]) for r in crowd) / sum(int(r["gt_small"]) for r in crowd)
                else:
                    expected = mean(float(r[metric]) for r in subset if r[metric])
                close(v, expected, (key, metric))
            values[split, model] = scores
    return values


def percentile(values, q):
    index = (len(values) - 1) * q / 100
    lo = int(index)
    return values[lo] + (index - lo) * (values[lo + 1] - values[lo])


def verify_timing():
    samples = read("timing-ms.csv")
    rounds = load("rounds.json")
    latency = {r["route"]: r for r in read("latency.csv")}
    names = {r["image"] for r in read("hits-500.csv") if r["split"] == "test-dev"}
    check(len(rounds) == 3 and len(samples) == 4830 and len(latency) == 10, "timing totals")
    for i, rnd in enumerate(rounds, 1):
        rows = [r for r in samples if int(r["round"]) == i]
        check(len(rows) == rnd["images"] == 1610 and {r["image"] for r in rows} == names, i)
        for route in latency:
            times = sorted(float(r[route]) for r in rows)
            check(times[0] > 0 and all(map(math.isfinite, times)), route)
            stats = {"mean": mean(times), "fps": 1000 / mean(times)}
            stats.update({f"p{q}": percentile(times, q) for q in (50, 95, 99)})
            for k, v in stats.items():
                close(v, rnd["stats"][route][k], (i, route, k))
    for route, row in latency.items():
        for k in ("p50", "p95", "p99", "mean", "fps"):
            close(row[k], median(r["stats"][route][k] for r in rounds), (route, k))
    return rounds, latency


def main():
    plan = load("protocol.json")
    checks = load("training-checks.json")
    epochs = read("epochs.csv")
    check(len(epochs) == 360 and checks["status"]["exit_code"] == "0", "training")
    for j in MODELS:
        w = plan["weights"][j]
        check(w["sha256"] == checks["weights"][j[0]]["last"]["sha256"], j)
        if w["parent"]:
            check(plan["training"][j]["parent_sha256"] == plan["weights"][w["parent"]]["sha256"], j)
        rows = [r for r in epochs if r["group"] == j]
        check([float(r["epoch"]) for r in rows] == list(range(1, w["epoch"] + 1)), j)
        (summary,) = [t for t in read("training.csv") if t["组别"] == j]
        close(float(rows[-1]["metrics/mAP50-95(B)"]) * 100, summary["mAP50-95 (%)"], j)
    scores = verify_accuracy(plan, 500)
    outcome = load("acceptance.json")
    pairs = read("contrasts_pp.csv")
    check(len(pairs) == 14, "pair count")
    delta = {}
    for split in plan["splits"]:
        for pair in plan["contrasts"]:
            a, b = pair.split("-")
            (row,) = [r for r in pairs if r["split"] == split and r["pair"] == pair]
            for k, v in scores[split, a].items():
                diff = 100 * (v - scores[split, b][k])
                close(diff, row[k], (split, pair, k))
                if split == "test-dev":
                    close(diff, outcome["results"][pair][k], (split, pair, k))
                    delta[pair, k] = diff
    rounds, latency = verify_timing()
    gains = {}
    for pair, reported in outcome["p95_reduction_pct"].items():
        a, b = pair.split(" vs ")
        gains[pair] = [100 * (1 - r["stats"][a]["p95"] / r["stats"][b]["p95"]) for r in rounds]
        for i, v in enumerate(gains[pair]):
            close(v, reported[i], (pair, i))
    resources = load("resources.json")
    saving = 100 * (1 - resources["C1"]["gflops"] / resources["B1"]["gflops"])
    close(saving, outcome["gflops_reduction_pct"], "GFLOPs")

    def meets(pair, **limits):
        return all(delta[pair, k] >= v for k, v in limits.items())

    speed = gains["F1_11 vs F1_00"]
    predictions = load("predictions.json")

    def exact(model):
        return all(not predictions[f"{split}_{model}"]["mismatches"] for split in plan["splits"]) and all(
            not route.startswith(model + "_") for rnd in rounds for _, route in rnd["mismatches"]
        )

    gates = {
        "C1-A1": meets("C1-A1", AP_S=0.8, AP_all=0, AR500_all=0),
        "C1-B1": meets("C1-B1", AP_S=-0.05, AP_all=-0.30) and saving >= 20,
        "F1-D1": meets("F1-D1", AP_S=0.8, AP_all=0, AR500_all=0, crowded_hit_rate=-0.20),
        "F1-E1": meets("F1-E1", AP_S=-0.05, AP_all=-0.10, AR500_all=-0.10, AP_L=-0.50)
        and median(gains["F1_00 vs E1_00"]) >= 5,
        "F1_11 vs F1_00": exact("F1")
        and min(speed) > 0
        and median(speed) >= 5
        and float(latency["F1_11"]["p50"]) <= float(latency["F1_00"]["p50"]),
        "D1 exact": exact("D1"),
        "F1 exact": exact("F1"),
    }
    check(gates == outcome["gates"], gates)
    print("Verified 360 epochs, 12 evaluations, 14 contrasts, 48,300 timings and gate decisions.")


if __name__ == "__main__":
    main()
