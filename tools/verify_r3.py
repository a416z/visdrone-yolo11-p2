"""Recompute mixed-precision decisions and summarize deployment tests from the local H study."""

import json
from statistics import median

if __package__:
    from .verify_q1 import H, check, close, index
else:
    from verify_q1 import H, check, close, index

DATA = H.parent / "r3-val"
ROUTES = ("fp32", "control", "R1", "R2", "R3")


def spread(xs):
    check(all(0 < x < float("inf") for x in xs), "invalid latency")
    return 100 * (max(xs) - min(xs)) / median(xs)


def verify():
    base = index(H / "val.csv", "model")
    weights = index(H / "training.csv", "model")
    protocol = json.loads((H / "protocol.json").read_bytes())
    timing = index(DATA / "timing.csv", "model", "attempt", "round")
    acc = index(DATA / "accuracy.csv", "model", "route")
    parity = index(DATA / "parity.csv", "model")
    soak = index(DATA / "soak.csv", "model", "minute")
    gap = index(DATA / "gap.csv", "model", "mode")
    check((len(timing), len(acc), len(parity), len(soak), len(gap)) == (12, 8, 2, 30, 8), "record counts")
    eligible = set(ROUTES[2:])
    for m in ["H1", "H2"]:
        for a in ("1", "2"):
            rounds = [timing[m, a, str(i)] for i in range(1, 4)]
            for row in rounds:
                check(int(row["control_diff"]) == int(row["fp32_diff"]) == 0, "control mismatch")
                check(all(0 <= int(row[k + "_diff"]) <= protocol["images"] for k in ROUTES), "output counts")
            samples = {k: [float(r[k + "_p95_ms"]) for r in rounds] for k in ROUTES}
            gains = {k: [100 * (1 - x / y) for x, y in zip(samples[k], samples["fp32"])] for k in ROUTES}
            ranges = {k: spread(v) for k, v in samples.items()}
            noise = median(map(abs, gains["control"]))
            stable = max(*ranges.values(), noise) <= 3
            print(f"{m} attempt {a}: max spread {max(ranges.values()):.2f}%, control {noise:.2f}%, stable={stable}")
            if a == "1":
                check(not stable, "Unexpected repeat after stable first attempt")
                continue
            for k in ("fp32", "R1", "R2", "R3"):
                d = {
                    field: float(acc[m, k][field + "_pct"]) - float(base[m,][field + "_pct"])
                    for field in protocol["limits_pp"]
                }
                if k == "fp32":
                    for v in d.values():
                        close(v, 0, m)
                gain = median(gains[k])
                if not stable or gain < 10 or any(d[f] < v for f, v in protocol["limits_pp"].items()):
                    eligible.discard(k)
                print(
                    f"  {k} {median(samples[k]):.3f} ms, reduction {gain:.2f}%, spread {ranges[k]:.2f}%, AP_S {d['AP_S']:+.4f} pp"
                )
        ref = parity[m,]
        check(ref["weights_sha256"] == weights[m,]["last_sha256"], m)
        check(int(ref["images"]) == protocol["images"] and int(ref["mismatch"]) == 0, m)
        minutes = [soak[m, str(i)] for i in range(1, 16)]
        n = 0
        for r in minutes:
            n += int(r["samples"])
            check(n == int(r["frames"]) and int(r["samples"]) > 0, m)
            check(0 < float(r["allocated_MiB"]) <= float(r["peak_MiB"]) <= float(r["reserved_MiB"]), m)
        p = [float(r["p95_ms"]) for r in minutes]
        print(f"{m} {n} frames, per-minute P95 {median(p):.3f} ms ({min(p):.3f} to {max(p):.3f})")
        for mode in ("single_deploy", "paired_deploy", "paired_experiment", "burst_deploy"):
            v = [float(gap[m, mode][f"round{i}_ms"]) for i in range(1, 4)]
            print(f"  {mode} {median(v):.3f} ms, spread {spread(v):.2f}%")
    print("Eligible across both seeds:", sorted(eligible))


if __name__ == "__main__":
    verify()
