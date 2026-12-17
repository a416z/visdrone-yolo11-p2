"""Regenerate the validation and fine-tuning figures from the backbone ablation archive."""

import csv
import json
from html import escape
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results/backbone-val"
INK, MUTED, GRID = "#102c47", "#486177", "#d6e1e9"
COLORS = {"H": "#006e65", "L": "#265b9b", "J": "#a34c20"}


def rows(file):
    with (DATA / file).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def label(x, y, text, size=17, color=INK, weight=500, anchor="start"):
    return (
        f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}" '
        f'text-anchor="{anchor}">{escape(text)}</text>'
    )


def line(x1, y1, x2, y2, color=GRID, width=1):
    return f'<path d="M{x1} {y1}L{x2} {y2}" stroke="{color}" stroke-width="{width}"/>'


def dot(x, y, color, seed):
    if seed == "1":
        return f'<circle cx="{x}" cy="{y}" r="6" fill="{color}" stroke="white" stroke-width="1.5"/>'
    return f'<path d="M{x} {y - 6}l6 6 -6 6 -6 -6Z" stroke="{color}" fill="white" stroke-width="2.5"/>'


def write(name, height, title, description, elements):
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="{height}" viewBox="0 0 1040 {height}" '
        'role="img" aria-labelledby="title desc">',
        f'<title id="title">{escape(title)}</title><desc id="desc">{escape(description)}</desc>',
        '<style>text {font-family:"Segoe UI","Microsoft YaHei","PingFang SC","Noto Sans CJK SC",sans-serif;'
        "font-variant-numeric:tabular-nums}</style>",
        f'<rect width="1040" height="{height}" rx="14" fill="#f8fafc"/>',
        label(24, 37, title, 22, INK, 700),
        line(24, 56, 1016, 56),
        *elements,
        "</svg>",
    ]
    (ROOT / "docs" / name).write_bytes(("\n".join(lines) + "\n").encode("utf-8"))


def comparison(training, val):
    layers = json.loads((DATA / "protocol.json").read_bytes())["parent_layer_indices"]
    elements = [
        label(1016, 36, "VisDrone2019-DET   /   val   ·   548 张   ·   640 × 640", 17, MUTED, 500, "end"),
        label(24, 89, "模型", 17, INK, 700),
        label(237, 89, "主干网络  ·  原第 8–10 层", 17, INK, 700, "middle"),
        label(490, 89, "参数量", 17, INK, 700, "end"),
        label(605, 89, "GFLOPs", 17, INK, 700, "end"),
        label(790, 89, "小目标 AP (%)", 17, INK, 700, "middle"),
        label(1016, 89, "均值 (%)", 17, INK, 700, "end"),
    ]

    def xpos(v):
        return round(660 + (v - 8) * 130, 2)

    for t in (8, 8.5, 9, 9.5, 10):
        x = xpos(t)
        elements.extend([line(x, 108, x, 260), label(x, 283, str(t), 15, MUTED, 500, "middle")])
    for j, (g, color) in enumerate(COLORS.items()):
        y = 131 + j * 53
        elements.append(label(43, y + 7, g, 23, color, 700, "middle"))
        elements.append(line(115, y, 353, y, "#9baec0", 2))
        for i, block in enumerate(("C3k2", "SPPF", "C2PSA"), 8):
            x = 135 + (i - 8) * 103
            kept = i in layers[g]
            style = f'fill="{color}"' if kept else 'fill="#f8fafc" stroke="#8598aa" stroke-dasharray="5 3"'
            elements.append(f'<rect x="{x - 43}" y="{y - 16}" width="86" height="32" rx="6" {style}/>')
            elements.append(label(x, y + 6, block if kept else "—", 16, "white" if kept else MUTED, 600, "middle"))
        r = training[g + "1"]
        elements += [
            label(490, y + 6, f"{int(r['parameters']) / 1e6:.3f} M", 18, INK, 500, "end"),
            label(605, y + 6, f"{float(r['gflops']):.3f}", 18, INK, 500, "end"),
        ]
        v = [float(val[g + s]["AP_S_pct"]) for s in "12"]
        x1, x2 = map(xpos, v)
        elements += [
            line(x1, y, x2, y, color, 2),
            dot(x1, y, color, "1"),
            dot(x2, y, color, "2"),
            label(1016, y + 7, f"{mean(v):.3f}", 21, color, 700, "end"),
        ]
    elements.extend(
        [
            label(24, 315, "虚线框表示移除该模块，三组均保留 P2、P3、P4 检测分支。", 16, MUTED),
            dot(711, 309, INK, "1"),
            label(730, 315, "种子 1", 16, MUTED),
            dot(849, 309, INK, "2"),
            label(868, 315, "种子 2", 16, MUTED),
        ]
    )
    write(
        "backbone-val.svg",
        337,
        "主干网络消融与小目标检测精度",
        "逐组标出两次验证集观测。H 保留 C3k2、SPPF 和 C2PSA，L 移除 C2PSA，J 仅保留 SPPF。",
        elements,
    )


def curves(training):
    history = rows("epochs.csv")
    elements = [label(1016, 36, "训练器验证指标   /   mAP50–95 (%)", 17, MUTED, 500, "end")]
    for j, (g, color) in enumerate(COLORS.items()):
        x = 28 + j * 105
        elements.extend([line(x, 389, x + 33, 389, color, 4), label(x + 44, 395, g, 17, color, 700)])
    elements.extend(
        [
            '<circle cx="389" cy="389" r="5" stroke="#486177" stroke-width="2" fill="white"/>',
            label(406, 395, "中断前的最后一轮", 16, MUTED),
            label(1016, 395, "横轴为微调轮次", 16, MUTED, 500, "end"),
        ]
    )

    def ypos(v):
        return round(335 - (v - 14.5) * 41, 2)

    for i, s in enumerate("12"):
        left = 63 + 510 * i
        elements.append(label(left, 88, f"随机种子 {s}", 18, INK, 650))
        for level in range(15, 21):
            y = ypos(level)
            elements.extend([line(left, y, left + 361, y), label(left - 12, y + 5, str(level), 15, MUTED, 500, "end")])
        for n in (1, 5, 10, 15, 20):
            x = left + 19 * (n - 1)
            elements.extend([line(x, 112, x, 335, "#e6edf2"), label(x, 356, str(n), 15, MUTED, 500, "middle")])
        for g, color in COLORS.items():
            model = g + s
            points = [
                (left + 19 * (int(r["epoch"]) - 1), 100 * float(r["metrics/mAP50-95(B)"]))
                for r in history
                if r["model"] == model
            ]
            path = " ".join(f"{x},{ypos(v)}" for x, v in points)
            elements.append(
                f'<polyline points="{path}" fill="none" stroke="{color}" stroke-width="3" stroke-linejoin="round"/>'
            )
            resume = training[model]["resume_after_epoch"]
            if resume:
                x, v = points[int(resume) - 1]
                elements.append(
                    f'<circle cx="{x}" cy="{ypos(v)}" r="5" fill="white" stroke="{color}" stroke-width="2.5"/>'
                )
            x, v = points[-1]
            elements.extend(
                [
                    f'<circle cx="{x}" cy="{ypos(v)}" r="3.5" fill="{color}"/>',
                    label(x + 10, ypos(v) + 5, f"{v:.3f}", 15, color, 650),
                ]
            )
    write(
        "backbone-training.svg",
        417,
        "六组模型的 20 轮微调曲线",
        "同一纵轴范围，按随机种子分图。空心圆标注中断前的最后一轮。两次末轮 mAP50–95 均为 H 高于 L、L 高于 J。",
        elements,
    )


if __name__ == "__main__":
    training = {r["model"]: r for r in rows("training.csv")}
    comparison(training, {r["model"]: r for r in rows("val.csv")})
    curves(training)
