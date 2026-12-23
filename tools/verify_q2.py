"""Check the archived Q2 replays, paired fine-tuning and val decision with the standard library."""

import csv
import hashlib
import json
import math
import re
from itertools import product
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results/q2-val"
RUNS = ("H1", "C1", "H2", "C2")
CATEGORIES = "pedestrian people bicycle car van truck tricycle awning-tricycle bus motor".split()
METRICS = {f"{m}_{s}" for m in ("AP", "AP50", "AP75", "AR500") for s in ("all", "S", "M", "L", "tiny")}


def check(condition, context):
    if not condition:
        raise ValueError(context)


def close(a, b, context):
    check(math.isclose(float(a), float(b), rel_tol=0, abs_tol=1e-9), f"{context}: {a} vs {b}")


def index(name, *keys):
    with (DATA / name).open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    result = {tuple(row[k] for k in keys): row for row in rows}
    check(len(rows) == len(result), f"Duplicate keys in {name}")
    return result


def verify_replays(p):
    rows = index("replay.csv", "arm", "panel", "model", "group", "phase")
    panels = [("A", "original"), ("B", "original"), ("C", "original"), ("C", "fresh")]
    models = ("init1", "last1", "init2", "last2")
    check(len(rows) == len(panels) * len(models) * 2 * 3, "Replay row count")
    donors = index("donors.csv", "panel", "model")
    check(set(donors) == set(product(("original", "fresh"), models)), "Donor rows")
    thresholds = p["replay"]
    check((thresholds["min_tiny_drop_pp"], thresholds["min_other_drop_pp"]) == (1.0, -0.1), "Replay criteria")
    for arm, panel in panels:
        for model, group in product(models, ("tiny", "other")):
            key = arm, panel, model, group
            total, on, off = [rows[(*key, phase)] for phase in ("all", "mosaic", "closed")]
            for field in ("n", "zero_h", "zero_candidate", "gain", "lost"):
                check(int(total[field]) == int(on[field]) + int(off[field]), (key, field))
            for row in (total, on, off):
                n, h, c, gain, lost = (int(row[k]) for k in ("n", "zero_h", "zero_candidate", "gain", "lost"))
                check(0 <= gain <= h <= n and 0 <= lost <= n - h and h - c == gain - lost, key)
                close(row["drop_pp"], 100 * (h - c) / n, key)
                if panel == "original":
                    ref = rows["C", panel, model, group, row["phase"]]
                    check((row["n"], row["zero_h"]) == (ref["n"], ref["zero_h"]), key)
            passed = float(total["drop_pp"]) >= thresholds[f"min_{group}_drop_pp"]
            check(passed == (arm == "C" or group == "other"), key)
    reductions = [100 * (1 - float(r["weight1"]) / float(r["weight0"])) for r in donors.values()]
    print(f"Replay checks passed. Donor mean weight reduction: {min(reductions):.2f} to {max(reductions):.2f}%")
    smoke = p["smoke"]
    h, c = (smoke["results"][k]["median_s"] for k in ("control", "C"))
    close(100 * (c / h - 1), smoke["overhead_pct"], "Short training overhead")
    check(smoke["matched"] == 32 and smoke["overhead_pct"] <= 10 and smoke["formal_allowed"], "Short training")


def verify_training(p, scores):
    train = index("training.csv", "run")
    epochs = index("epochs.csv", "run", "epoch")
    previous = index("../backbone-val/training.csv", "model")
    check(set(train) == set(scores) == {(run,) for run in RUNS}, "Expected two new H/C pairs")
    check(len(epochs) == 80 and p["evaluation_epoch"] == 20 and p["architecture"] == "H", "Training plan")
    check(len({r["last_sha256"] for r in train.values()}) == 4, "Repeated weights")
    for run in RUNS:
        row = train[run,]
        seed = run[1]
        ref = previous["H" + seed,]
        for k in ("seed", "parent", "parent_sha256", "epochs", "parameters", "gflops"):
            check(row[k] == ref[k], (run, k))
        for k in ("inputs_sha256", "loader_seed"):
            check(row[k] == train["H" + seed,][k], (run, k))
        for k in ("parent_sha256", "last_sha256", "inputs_sha256"):
            check(re.fullmatch("[0-9a-f]{64}", row[k]), (run, k))
        check(row["last_sha256"] == scores[run,]["weights_sha256"] != ref["last_sha256"], (run, "val weights"))
        check(int(row["batches"]) == 1618 * 20 and int(row["images"]) == 6471 * 20, run)
        moved = int(row["moved_images"])
        check(0 <= moved <= int(row["images"]) and (moved > 0) == run.startswith("C"), run)
        new_geo = int(row["new_geo"])
        check(new_geo >= moved and (new_geo > 0) == (moved > 0), run)
        check(int(row["resume_after_epoch"]) == (12 if run == "C2" else 0), run)
        for i in range(1, 21):
            log = epochs[run, str(i)]
            check(all(math.isfinite(float(v)) for k, v in log.items() if k != "run"), (run, i))
    resume = p["C2_resume"]
    check(resume["start_epoch"] == 13 and resume["replayed_batches"] == 3236, "C2 replay")
    check(resume["augmentation_rng_restored"] is False and resume["mosaic_closed_before_workers"], "C2 resume")
    for name in ("shift_q2.py", "tal_q2c.py"):
        source = (ROOT / "experiments/q2" / name).read_bytes().replace(b"\r\n", b"\n")
        check(
            hashlib.sha256(source).hexdigest() == p["initial_sources_sha256"][name] == resume["sources_sha256"][name],
            name,
        )


def verify_support(p, classes):
    support = index("support.csv", "category", "area")
    totals = {"all": 38599, "S": 26441, "M": 11104, "L": 1068, "tiny": 11876}
    check(set(support) == set(product(CATEGORIES, totals)), "Class support rows")
    for area, total in totals.items():
        check(sum(int(support[cat, area]["boxes"]) for cat in CATEGORIES) == total, area)
    for (cat, area), row in support.items():
        boxes, images = int(row["boxes"]), int(row["images"])
        check(0 < images <= min(boxes, p["images"]), (cat, area))
        # Recall is averaged over ten IoU thresholds with the same number of ground truths.
        for run in RUNS:
            hits = float(classes[run, cat][f"AR500_{area}_pct"]) * boxes * 10 / 100
            close(hits, round(hits), (run, cat, area, "recall count"))


def verify_val(p, scores):
    classes = index("classes.csv", "run", "category")
    deltas = index("contrasts.csv", "metric")
    check(set(classes) == set(product(RUNS, CATEGORIES)), "Class rows")
    verify_support(p, classes)
    check(set(deltas) == {(m,) for m in METRICS | {"crowded_hit_rate", "cap_rate"}}, "Metric rows")
    for (run,), row in scores.items():
        for metric in METRICS:
            k = metric + "_pct"
            values = [float(classes[run, cat][k]) for cat in CATEGORIES]
            check(all(0 <= v <= 100 for v in values), (run, k))
            close(mean(values), row[k], (run, k))
        for count, denominator, rate in (
            ("dense_hits", "crowded_gt", "crowded_hit_rate_pct"),
            ("at_cap", "images", "cap_rate_pct"),
        ):
            n = int(row[count])
            check(0 <= n <= p[denominator], (run, count))
            close(100 * n / p[denominator], row[rate], run)
    passed = True
    for (metric,), row in deltas.items():
        k = metric + "_pct"
        values = [float(scores["C" + s,][k]) - float(scores["H" + s,][k]) for s in "12"]
        for field, value in zip(("seed1_pp", "seed2_pp", "mean_pp", "sd_pp"), [*values, mean(values), stdev(values)]):
            close(value, row[field], (metric, field))
        if metric in p["limits_pp"] and min(values) < p["limits_pp"][metric]:
            passed = False
        if metric == "AP_S":
            small = values
    check(p["adoption"] == {"both_AP_S_positive": True, "min_mean_AP_S_pp": 0.30}, "Adoption criteria")
    adopted = passed and min(small) > 0 and mean(small) >= p["adoption"]["min_mean_AP_S_pp"]
    check(p["decision"] == {"passed": passed, "adopted": adopted}, "Decision mismatch")
    print(f"AP_S (C-H): {small[0]:+.5f}, {small[1]:+.5f} pp. Mean {mean(small):+.5f} pp")
    print(f"Verified 4 runs, 80 epochs, 40 class rows, 22 contrasts. Within limits: {passed}. Adopt Q2-C: {adopted}.")


def verify():
    p = json.loads((DATA / "protocol.json").read_bytes())
    ref = json.loads((DATA / p["shared_protocol"]).read_bytes())
    for k in (
        "images",
        "crowded_images",
        "crowded_gt",
        "crowded_min_small_gt",
        "inference",
        "training",
        "evaluation",
        "limits_pp",
    ):
        check(p[k] == ref[k], f"Shared protocol: {k}")
    verify_replays(p)
    scores = index("val.csv", "run")
    verify_training(p, scores)
    verify_val(p, scores)


if __name__ == "__main__":
    verify()
