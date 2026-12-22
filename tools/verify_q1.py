"""Check Q1 against the archived local H controls. Only Python's standard library is needed."""

import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
Q = ROOT / "results/q1-val"
H = ROOT / "results/backbone-val"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def close(x, y, context):
    check(math.isclose(float(x), float(y), abs_tol=1e-9), f"{context}: {x} vs {y}")


def index(path, *keys):
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    data = {tuple(row[k] for k in keys): row for row in rows}
    check(len(rows) == len(data), f"Duplicate rows in {path.name}")
    return data


def verify():
    protocol = json.loads((Q / "protocol.json").read_bytes())
    ref = json.loads((Q / protocol["reference"]).read_bytes())
    train = index(Q / "training.csv", "model")
    baseline = index(H / "training.csv", "model")
    epochs = index(Q / "epochs.csv", "model", "epoch")
    scores = index(Q / "val.csv", "model")
    controls = index(H / "val.csv", "model")
    groups = index(Q / "classes.csv", "model", "category")
    old = index(H / "classes.csv", "model", "category")
    cats = [c for model, c in old if model == "H1"]
    contrasts = index(Q / "contrasts.csv", "metric")
    check(len(train) == len(scores) == 2 and len(epochs) == 40, "Q1 training rows")
    check(len(cats) == 10 and len(groups) == 20 and len(contrasts) == 22, "Q1 scoring rows")
    check((protocol["area_lt_input_px2"], protocol["nwd_weight"], protocol["nwd_C_px"]) == (1024, 0.1, 12.8), "Q1 loss")
    keys = [k for k in controls["H1",] if k.endswith("_pct")]
    metrics = [k for k in old["H1", cats[0]] if k.endswith("_pct")]
    check(len(keys) == 22 and len(metrics) == 20, "metric columns")
    for s in ("1", "2"):
        model = f"Q1-s{s}"
        r, base = train[model,], baseline["H" + s,]
        for field in ("seed", "parent", "parent_sha256", "stream_sha256", "epochs", "parameters", "gflops"):
            check(r[field] == base[field], (model, field))
        check(r["resume_after_epoch"] == {"1": "4|15", "2": "3"}[s], model)
        log = [epochs[model, str(i)] for i in range(1, 21)]
        check(all(math.isfinite(float(v)) for t in log for k, v in t.items() if k != "model"), model)
        curve = [float(t["metrics/mAP50-95(B)"]) * 100 for t in log]
        close(curve[-1], r["trainer_val_last_pct"], model)
        close(max(curve), r["trainer_val_peak_pct"], model)
        check(curve.index(max(curve)) + 1 == int(r["peak_epoch"]), model)
        val = scores[model,]
        for k in metrics:
            values = [float(groups[model, c][k]) for c in cats]
            check(all(0 <= v <= 100 for v in values), (model, k))
            close(mean(values), val[k], (model, k))
        close(100 * int(val["dense_hits"]) / ref["crowded_gt"], val["crowded_hit_rate_pct"], model)
        close(100 * int(val["at_cap"]) / ref["images"], val["cap_rate_pct"], model)

    failures = {1: [], 2: []}
    for key in keys:
        metric = key[:-4]
        row = contrasts[metric,]
        check(row["contrast"] == "Q1-H", metric)
        values = [float(scores[f"Q1-s{s}",][key]) - float(controls[f"H{s}",][key]) for s in (1, 2)]
        for k, v in zip(("seed1_pp", "seed2_pp", "mean_pp", "sd_pp"), [*values, mean(values), stdev(values)]):
            close(v, row[k], (metric, k))
        for s, v in enumerate(values, 1):
            if metric in ref["limits_pp"] and v < ref["limits_pp"][metric]:
                failures[s].append(metric)
        if metric == "AP_S":
            print(f"AP_S (pp) {values[0]:+.4f}, {values[1]:+.4f}, mean {mean(values):+.4f}")
            print("Both met improvement target:", all(v >= protocol["goal_AP_S_pp"] for v in values))
    print("Below per-seed floors:", failures)
    delta = {
        c: [float(groups[f"Q1-s{s}", c]["AP_S_pct"]) - float(old[f"H{s}", c]["AP_S_pct"]) for s in (1, 2)] for c in cats
    }
    close(mean(mean(v) for v in delta.values()), contrasts["AP_S",]["mean_pp"], "class decomposition")
    print("Truck + bus contribution (pp):", sum(mean(delta[c]) for c in ("truck", "bus")) / len(cats))
    return delta


if __name__ == "__main__":
    verify()
    print("Verified 40 epochs, 20 per-class rows and 22 paired contrasts.")
