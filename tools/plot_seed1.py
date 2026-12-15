"""Regenerate the two seed 1 figures from archived CSVs with matplotlib."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results/seed1"
NAVY, MUTED, LINE = "#102943", "#4B657D", "#DFE9F0"
BLUE, TEAL, SLATE = "#2456C4", "#00796E", "#657E95"
FONTS = ("Microsoft YaHei", "Noto Sans CJK SC", "PingFang SC", "Source Han Sans SC")
CJK = next((font for font in FONTS if font in fontManager.get_font_names()), None)
if CJK is None:
    raise SystemExit(f"Install one of these Chinese fonts before plotting: {', '.join(FONTS)}")
plt.rcParams.update(
    {
        "font.family": ["DejaVu Sans", CJK],
        "axes.unicode_minus": False,
        "text.color": NAVY,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
    }
)


def read(name):
    with (DATA / name).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def overview():
    models = ["A1", "B1", "C1", "D1", "E1", "F1"]
    labels = ["YOLO11n", "标准 P2", "PPT", "YOLO11n", "PPT", "PPT"]
    scales = ["P3–P5", "P2–P5", "P2–P5", "P3–P5", "P2–P5", "P2–P4"]
    colors = [SLATE, BLUE, TEAL, SLATE, TEAL, TEAL]
    scores = {r["model"]: r for r in read("accuracy-500.csv") if r["split"] == "test-dev"}
    latency = {r["route"]: float(r["p95"]) for r in read("latency.csv")}
    fig = plt.figure(figsize=(12, 5.1), facecolor="#F7FAFD")
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 1200), ylim=(510, 0))
    ax.axis("off")

    def label(x, y, s, size=12, color=NAVY, bold=False, ha="left"):
        ax.text(x, y, s, fontsize=size, color=color, va="center", ha=ha, weight="bold" if bold else "normal")

    label(34, 36, "多尺度目标检测精度与推理延迟", 18, bold=True)
    label(1164, 36, "VisDrone2019-DET test-dev   ·   1,610 张图像   ·   seed 1", 12, MUTED, ha="right")
    label(34, 92, "Epochs", 11, MUTED)
    label(113, 92, "组别", 11, MUTED)
    label(164, 92, "模型", 11, MUTED)
    label(264, 92, "检测尺度", 11, MUTED)
    keys = [
        ("AP_S", r"$\mathbf{AP}_{\mathbf{S}}$ (%)  ↑", 7),
        ("AP_all", "整体 AP (%)  ↑", 15),
        ("p95", "单帧延迟 P95 (ms)  ↓", 20),
    ]
    for i, (_, title, _) in enumerate(keys):
        x = 362 + 275 * i
        if i == 0:
            # Keep CJK text outside Matplotlib's math renderer.
            label(x, 92, "小目标", 12, bold=True)
            x += 56
        label(x, 92, title, 12, bold=True)
    for y in [65, 117, 277, 437]:
        ax.plot([34, 1164], [y, y], lw=1, c=LINE)
    for i, j in enumerate(models):
        y = 144 + i * 53
        if i in (0, 3):
            label(60, y + 53, str(100 if i == 0 else 120), 12, MUTED, True, "center")
        label(113, y, j, 13, colors[i], True)
        label(164, y, labels[i], 11)
        label(264, y, scales[i], 11)
        for c, (key, _, maxval) in enumerate(keys):
            v = latency[j + "_00"] if key == "p95" else 100 * float(scores[j][key])
            x = 362 + 275 * c
            for width, color in [(168, "#E4ECF3"), (168 * v / maxval, colors[i])]:
                ax.add_patch(Rectangle((x, y - 6), width, 12, color=color, lw=0))
            label(x + 252, y, f"{v:.3f}", 12, NAVY, True, "right")
    label(34, 473, "640 × 640   ·   FP32   ·   batch = 1   ·   max_det = 500", 11, MUTED)
    label(1164, 473, "RTX 4070 Laptop   ·   基准实现   ·   三次测试的 P95 中位数", 11, MUTED, ha="right")
    fig.savefig(ROOT / "docs/seed1-overview.png", dpi=160)
    plt.close(fig)


def details():
    epochs = read("epochs.csv")
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.7), gridspec_kw={"width_ratios": [1, 1, 1.1]})
    fig.subplots_adjust(left=0.05, right=0.985, top=0.80, bottom=0.18, wspace=0.46)
    for ax in axes:
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6, labelsize=10)
    for ax, groups, title in zip(axes, ["ABC", "DEF"], ["主训练", "微调"]):
        ax.grid(axis="y", color=LINE)
        ax.set_title(title + " · val mAP@0.50:0.95 (%)", loc="left", weight="bold", pad=30, color=NAVY, fontsize=12)
        for letter, color in zip(groups, [SLATE, BLUE, TEAL]):
            data = [float(e["metrics/mAP50-95(B)"]) * 100 for e in epochs if e["group"] == letter + "1"]
            ax.plot(range(1, len(data) + 1), data, color=color, lw=1.7, label=letter + "1")
        ax.set_xticks([1, 25, 50, 75, 100] if groups == "ABC" else [1, 5, 10, 15, 20])
        ax.set_xlabel("Epoch", color=MUTED, labelpad=7)
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncol=3, frameon=False, borderaxespad=0, columnspacing=1)
    ax = axes[2]
    ap = {
        (r["model"], r["category"]): float(r["AP_S"]) * 100 for r in read("classes-500.csv") if r["split"] == "test-dev"
    }
    deltas = sorted((v - ap["D1", k], k) for (m, k), v in ap.items() if m == "F1")
    ax.set_title(
        r"F1 − D1 · test-dev $\Delta\mathbf{AP}_{\mathbf{S}}$ by class",
        loc="left",
        weight="bold",
        pad=30,
        color=NAVY,
        fontsize=12,
    )
    ax.axvline(0, color=MUTED, lw=1)
    ax.set_yticks(range(len(deltas)), [k for _, k in deltas])
    for i, (d, _) in enumerate(deltas):
        color = TEAL if d > 0 else "#B64B29"
        ax.barh(i, d, height=0.49, color=color)
        ax.text(max(d, 0) + 0.06, i, f"{d:+.3f}", color=color, va="center", fontsize=10)
    ax.set(xlim=(-0.23, 4.4), xticks=[0, 1, 2, 3, 4])
    ax.set_xlabel("小目标平均精度差值（pp）", color=MUTED, labelpad=7)
    fig.savefig(ROOT / "docs/seed1-details.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    details()
    overview()
