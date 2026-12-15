"""Recompute the proposed release checks from benchmark_final.py output (standard library only)."""

import argparse
import json
import math
from pathlib import Path
from statistics import median, quantiles

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE / "results/phase-final/evidence.json"


def evaluate(report, evidence):
    protocol = ("conf", "iou", "max_det", "input_size", "batch", "tf32", "dtype", "warmup")
    if report["smoke"] or report["sha256"] != evidence["weights"]["three-head"]:
        raise ValueError("A full run with the frozen checkpoint is required")
    if any(report.get(k) != evidence["settings"][k] for k in protocol):
        raise ValueError("Benchmark settings differ from the frozen protocol")
    if len(report.get("rounds", [])) != 3 or report["device"] == "cpu":
        raise ValueError("Three complete GPU timing rounds are required")

    checks, deltas = {}, {}
    for split, key in (("val", "val"), ("test-dev", "score")):
        ref = evidence[key]
        result = report["quality"][split]
        checks[split + "_parity"] = result["exact_images"] == ref["images"]
        old = ref["quality"]["static"]
        delta = {k: 100 * (result["scores"][k] - v) for k, v in old["scores"].items()}
        delta["crowded"] = 100 * (result["crowded"]["small_recall50"] - old["crowded"]["small_recall50"])
        deltas[split] = delta
        checks[split + "_crowd_set"] = all(
            result["crowded"][field] == old["crowded"][field] for field in ("images", "min_small_gt")
        )
        checks[split + "_accuracy"] = all(
            delta[k] >= -limit for k, limit in dict(AP_S=0.05, AP=0.10, AR500=0.10, AP_L=0.20, crowded=0.20).items()
        )

    latency = []
    expected_order = None
    for run in report["rounds"]:
        samples = run["samples_ms"]
        names = [s["image"] for s in samples]
        if len(set(names)) != 1610 or len(names) != 1610 or (expected_order is not None and names != expected_order):
            raise ValueError("Incomplete or unmatched test-dev timing samples")
        expected_order = names
        stats = {}
        for route in ("stock", "final"):
            values = [s[route] for s in samples]
            if any(not math.isfinite(v) or v <= 0 for v in values):
                raise ValueError("Invalid latency sample")
            p = quantiles(values, n=100, method="inclusive")
            stats[route] = dict(p50=median(values), p95=p[94], p99=p[98])
        stats["p95_reduction_percent"] = 100 * (1 - stats["final"]["p95"] / stats["stock"]["p95"])
        latency.append(stats)
    savings = [s["p95_reduction_percent"] for s in latency]
    medians = {k: {m: median(s[k][m] for s in latency) for m in ("p50", "p95", "p99")} for k in ("stock", "final")}
    checks["p50"] = medians["final"]["p50"] <= medians["stock"]["p50"]
    checks["p95"] = min(savings) > 0 and median(savings) >= 5
    return dict(
        passed=all(checks.values()),
        checks=checks,
        delta_pp_vs_reference=deltas,
        rounds=latency,
        median_ms=medians,
        median_p95_reduction_percent=median(savings),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    try:
        result = evaluate(json.loads(args.report.read_bytes()), json.loads(EVIDENCE.read_bytes()))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(f"Invalid evidence: {exc}")
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
