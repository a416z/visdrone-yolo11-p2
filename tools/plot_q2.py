"""Render paired per-class AP_S changes for Q2-C from the published validation table."""

import csv
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
CATEGORIES = "pedestrian people bicycle car van truck tricycle awning-tricycle bus motor".split()


def read_deltas(path):
    scores = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["run"], row["category"]
            score = float(row["AP_S_pct"])
            if key in scores or not 0 <= score <= 100:
                raise ValueError(f"Invalid or duplicate AP_S for {key}")
            scores[key] = score
    if set(scores) != {(run, cat) for run in ("H1", "H2", "C1", "C2") for cat in CATEGORIES}:
        raise ValueError("Expected all ten categories for H1, H2, C1 and C2")
    return {cat: [scores[f"C{s}", cat] - scores[f"H{s}", cat] for s in (1, 2)] for cat in CATEGORIES}


def render(delta):
    ink, muted, blue, orange = "#172e48", "#45607b", "#006780", "#b74816"
    rows = sorted(delta.items(), key=lambda item: mean(item[1]))
    split = [cat for cat, (a, b) in rows if a * b < 0]
    largest, (first, second) = max(rows, key=lambda item: abs(item[1][0] - item[1][1]))
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="646" viewBox="0 0 1120 646" '
        'role="img" aria-labelledby="title desc">',
        '<title id="title">Q2-C 相对 H 的逐类小目标 AP 变化（百分点）</title>',
        f'<desc id="desc">按两个随机种子的平均变化升序排列。{len(split)} 类的变化方向相反。'
        f"{largest} 的差距最大，两个种子的变化分别为 {first:+.3f} 和 {second:+.3f} 个百分点。</desc>",
        '<rect width="1120" height="646" rx="16" fill="#f8fafc"/>',
        f'<g font-family="Segoe UI, Microsoft YaHei, sans-serif" fill="{ink}" font-size="18">',
    ]

    def label(x, y, content, color=ink, anchor="start", weight=400, size=18):
        svg.append(
            f'<text x="{x}" y="{y}" fill="{color}" text-anchor="{anchor}" '
            f'font-weight="{weight}" font-size="{size}">{content}</text>'
        )

    def marks(x1, x2, y1, y2):
        svg.append(f'<circle cx="{x1}" cy="{y1}" r="5.5" fill="{blue}"/>')
        svg.append(f'<path d="M{x2} {y2 - 7} l7 7 -7 7 -7 -7Z" fill="{orange}"/>')

    label(32, 43, "小目标 AP 的逐类变化", weight=700, size=26)
    label(32, 77, "Q2-C − H  /  百分点　·　VisDrone2019-DET val，548 张图像", muted)
    label(1088, 49, f"{len(split)} / {len(rows)} 类的变化方向相反", blue, "end", 600, 21)
    label(32, 122, "类别", muted, weight=600)
    marks(824, 925, 116, 116)
    label(890, 122, "种子 1", blue, "end", 600)
    label(991, 122, "种子 2", orange, "end", 600)
    label(1088, 122, "均值", muted, "end", 600)
    for i, (cat, _) in enumerate(rows):
        if cat in split:
            svg.append(f'<rect x="16" y="{138 + 44 * i}" width="1088" height="42" rx="6" fill="#e5eff7"/>')
    for tick in range(-5, 4):
        x = 565 + tick * 68
        color = "#8295a8" if tick == 0 else "#d5dfe8"
        svg.append(f'<path d="M{x} 137 V577" stroke="{color}" stroke-width="1.5"/>')
        label(x, 122, f"{tick / 10:+.1f}" if tick else "0", muted, "middle", size=17)
    for i, (cat, values) in enumerate(rows):
        y = 159 + i * 44
        label(32, y + 6, cat, weight=600 if cat == largest else 400)
        if min(values) < -0.52 or max(values) > 0.32:
            raise ValueError(f"Extend the horizontal scale for {cat}")
        a, b = [round(565 + value * 680, 2) for value in values]
        svg.append(f'<path d="M{a} {y - 7} L{b} {y + 7}" stroke="#8fa8ba" stroke-width="2"/>')
        marks(a, b, y - 7, y + 7)
        for x, value, color in zip((890, 991, 1088), (*values, mean(values)), (blue, orange, ink)):
            label(x, y + 6, f"{value:+.3f}", color, "end", 600 if color == ink else 400)
    label(32, 616, "浅蓝行表示两个种子的变化方向相反。按均值升序排列，均值用未舍入的差值计算。", muted, size=17)
    return "\n".join([*svg, "</g>", "</svg>", ""])


if __name__ == "__main__":
    changes = read_deltas(ROOT / "results/q2-val/classes.csv")
    (ROOT / "docs/q2-classes.svg").write_bytes(render(changes).encode("utf-8"))
