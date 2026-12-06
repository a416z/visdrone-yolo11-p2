"""Regenerate publication figures from the archived formal metrics and training CSVs."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from models import GROUPS


def main():
    root = Path(__file__).resolve().parents[1]
    source = root / "results/formal"
    protocol = json.loads((source / "protocol.json").read_text(encoding="utf-8"))
    summary = json.loads((source / "summary.json").read_text(encoding="utf-8"))
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), constrained_layout=True)
    colors = ["#718096", "#2563eb", "#0d9488", "#e69f00", "#9333ea"]
    for group, color in zip(GROUPS, colors):
        record = json.loads((source / group / "metrics.json").read_text(encoding="utf-8"))
        assert (record["group"], record["seed"], record["images"], record["checkpoint"]) == (
            group,
            0,
            1610,
            "epoch100_last",
        )
        compute = protocol["models"][group]["gflops"]
        for axis, metric in zip(axes, ("AP", "AP_S")):
            value = record["metrics"][metric] * 100
            assert abs(value - summary["groups"][group][metric]["mean_percent"]) < 1e-9
            axis.scatter(compute, value, s=90, color=color, label=group, zorder=3)
            offset = {"R32DW": (-5, -20), "PPT": (-12, 12), "R32": (8, 0)}.get(group, (7, 5))
            axis.annotate(group, (compute, value), xytext=offset, textcoords="offset points")
            axis.set_xlabel("GFLOPs at 640 (archived)")
            axis.set_ylabel(metric + " (%)")
            axis.grid(alpha=0.2)
            axis.margins(x=0.15, y=0.2)
    fig.suptitle("VisDrone test-dev | 100 epochs | seed 0 | fixed last.pt", fontsize=12)
    fig.savefig(root / "docs/comparison.png", dpi=180)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
    for group, color in zip(GROUPS, colors):
        with (source / group / "training.csv").open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream, skipinitialspace=True))
        assert [int(row["epoch"]) for row in rows] == list(range(1, 101)), group
        ax.plot(
            [int(row["epoch"]) for row in rows],
            [100 * float(row["metrics/mAP50-95(B)"]) for row in rows],
            color=color,
            label=group,
        )
    ax.set(xlabel="Epoch", ylabel="Validation mAP50-95 (%)", title="Training log validation metrics (not test-dev AP)")
    ax.legend(ncol=5, frameon=False)
    ax.grid(alpha=0.2)
    fig.savefig(root / "docs/training-curves.png", dpi=180)
    plt.close(fig)
    print("Five metric records, summary consistency and all 100-epoch logs verified; figures regenerated.")


if __name__ == "__main__":
    main()
