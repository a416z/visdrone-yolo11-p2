"""Check the per-image comparison and draw both GitHub figures without GPU dependencies."""

import argparse
import csv
import json
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results/q9-val"
INK, MUTED, BLUE, ACCENT = "#202326", "#4c535b", "#2c5574", "#ac482a"


def read_inputs():
    with (DATA / "stage-hits.csv").open(encoding="utf-8") as f:
        rows = [{k: int(v) for k, v in row.items()} for row in csv.DictReader(f)]
    assert [r["index"] for r in rows] == list(range(548))
    assert sum(r["small"] for r in rows) == 26441
    with (DATA / "q4-hits.csv").open(encoding="utf-8") as f:
        baseline = {r["run"]: r for r in csv.DictReader(f) if r["variant"] == "base70"}
    for seed in ("H1", "H2"):
        for t in (50, 75):
            key = f"{seed}_{t}_"
            for r in rows:
                b, g, loss = (r[key + m] for m in ("base", "gain", "loss"))
                assert 0 <= loss <= b <= r["small"] and 0 <= g <= r["small"] - b
            totals = [sum(r[key + m] for r in rows) for m in ("base", "gain", "loss")]
            assert totals[0] == int(baseline[seed][f"hits{t}"])
            print(seed, t, "base / gain / loss", *totals)
    dense = sorted((r for r in rows if r["small"] >= 67), key=lambda r: r["small"])
    assert (len(dense), sum(r["small"] for r in dense)) == (137, 13435)
    example = dense[len(dense) // 2]
    meta = json.loads((DATA / "stage-window.json").read_text(encoding="utf-8"))
    assert example["index"] == meta["index"]
    assert sum(map(sum, meta["spatial"])) == meta["candidates"]
    return rows, example, meta


def text(x, y, value, size=21, color=INK, anchor="middle"):
    return (
        f'<text x="{x:g}" y="{y:g}" font-size="{size}" fill="{color}" '
        f'text-anchor="{anchor}">{escape(str(value))}</text>'
    )


def line(x1, y1, x2, y2, stroke=INK, width=1, dashed=False):
    dash = ' stroke-dasharray="6 4"' if dashed else ""
    return f'<line x1="{x1:g}" y1="{y1:g}" x2="{x2:g}" y2="{y2:g}" stroke="{stroke}" stroke-width="{width}"{dash}/>'


def frame(x, y, w, h, stroke=INK, width=1, dashed=False):
    dash = ' stroke-dasharray="6 4"' if dashed else ""
    return (
        f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" fill="none" '
        f'stroke="{stroke}" stroke-width="{width}"{dash}/>'
    )


def circle(x, y, r, color):
    return f'<circle cx="{x:g}" cy="{y:g}" r="{r:.2f}" fill="{color}"/>'


def chart(name, title, description, height, layers, write):
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="{height}" viewBox="0 0 1080 {height}" '
        'role="img" aria-labelledby="heading detail">',
        f'<title id="heading">{escape(title)}</title><desc id="detail">{escape(description)}</desc>',
        '<style>text{font-family:"Times New Roman", "Liberation Serif", "Noto Serif CJK SC", "Noto Serif SC", '
        '"Songti SC", SimSun, serif;font-variant-numeric:tabular-nums}</style>',
        f'<rect width="1080" height="{height}" fill="white"/>',
        *layers,
        "</svg>",
    ]
    source = "\n".join(svg) + "\n"
    file = ROOT / "docs" / f"{name}.svg"
    if write:
        file.write_bytes(source.encode())
    else:
        assert file.read_text(encoding="utf-8") == source, f"Rebuild {name} with --plot"


def draw_window(row, meta, write):
    counts = meta["counts"]
    w, h = meta["shape"]
    x, y, r = meta["window"]
    assert (w, h, r) == (960, 540, 0.55)
    assert len(counts) == 7 and all(len(line) == 7 for line in counts)
    assert len(meta["spatial"]) == 18 and all(len(line) == 32 for line in meta["spatial"])
    top = max(map(max, counts))
    j, i = next((j, i) for j, line in enumerate(counts) for i, n in enumerate(line) if n == top)
    assert abs(x - w * (1 - r) * i / 6) < 1 and abs(y - h * (1 - r) * j / 6) < 1

    # Matrix rows follow the image convention (row 1 at the top).
    s = []
    left, top_y, cw, ch = 58, 26, 53, 42
    for iy, values in enumerate(counts):
        cy = top_y + iy * ch
        s.append(text(left - 19, cy + ch / 2 + 7, iy + 1, 20, MUTED))
        for ix, n in enumerate(values):
            cx = left + ix * cw
            shade = "".join(f"{round(255 - c * n / top):02x}" for c in (115, 84, 62))
            s += [
                f'<rect x="{cx}" y="{cy}" width="{cw}" height="{ch}" fill="#{shade}" stroke="white"/>',
                text(cx + cw / 2, cy + ch / 2 + 7, n, 22),
            ]
    for ix in range(7):
        s.append(text(left + (ix + 0.5) * cw, top_y + 7 * ch + 27, ix + 1, 20, MUTED))
    s += [
        frame(left, top_y, 7 * cw, 7 * ch, MUTED),
        frame(left + i * cw, top_y + j * ch, cw, ch, ACCENT, 3.3),
        text(left + 3.5 * cw, 394, "(a)  各候选窗口内的预测中心数", 23),
    ]

    # Spatial bin areas are proportional to counts. Overlay the actual crop in original pixels.
    a, b, scale = 510, 23, 0.55
    bottom = b + h * scale
    for tick in range(5):
        u, v = a + tick * w * scale / 4, b + tick * h * scale / 4
        s += [
            line(u, bottom, u, bottom + 6),
            text(u, bottom + 28, tick * w // 4, 20),
            line(a - 6, v, a, v),
            text(a - 11, v + 7, tick * h // 4, 20, anchor="end"),
        ]
    s.append(frame(a, b, w * scale, h * scale))
    for iy, values in enumerate(meta["spatial"]):
        for ix, n in enumerate(values):
            if n:
                s.append(circle(a + (ix + 0.5) * 30 * scale, b + (iy + 0.5) * 30 * scale, 2.45 * n**0.5, BLUE))
    for inset in (0, 0.025):
        s.append(
            frame(
                a + (x + w * inset) * scale,
                b + (y + h * inset) * scale,
                w * (r - 2 * inset) * scale,
                h * (r - 2 * inset) * scale,
                ACCENT if not inset else INK,
                2.6 if not inset else 1.4,
                bool(inset),
            )
        )
    s += [
        line(533, 54, 580, 54, ACCENT, 2.6),
        text(589, 61, "裁剪区", 19, anchor="start"),
        line(672, 54, 719, 54, INK, 1.4, True),
        text(728, 61, "计数区", 19, anchor="start"),
    ]
    for idx, n in enumerate((1, 5, 10)):
        u = 840 + idx * 65
        s += [circle(u, 54, 2.45 * n**0.5, BLUE), text(u + 14, 61, n, 19, anchor="start")]
    s.append(text(a + w * scale / 2, 394, "(b)  预测中心分布与裁剪位置（像素）", 23))
    base, gain, loss = (row["H1_50_" + k] for k in ("base", "gain", "loss"))
    desc = (
        f"H1 验证图 {row['index']}。第 {j + 1} 行第 {i + 1} 列有 {top} 个预测中心。"
        f"圆面积与格内预测数成正比。IoU ≥ 0.50 时，命中从 {base} 增至 {base + gain - loss}。"
    )
    chart("stage-window", "Q9-D 的窗口选择", desc, 418, s, write)


def marker(x, y, t):
    return circle(x, y, 7, BLUE) if t == 50 else frame(x - 6, y - 6, 12, 12, INK, 2.4)


def draw_hits(rows, write):
    groups = [
        ("全部含小目标的图像", [r for r in rows if r["small"]]),
        ("每图至少 67 个", [r for r in rows if r["small"] >= 67]),
        ("每图 1–66 个", [r for r in rows if 0 < r["small"] < 67]),
    ]
    a, b = 335, 905
    s = [
        marker(421, 31, 50),
        text(443, 38, "IoU ≥ 0.50", 22, anchor="start"),
        marker(615, 31, 75),
        text(637, 38, "IoU ≥ 0.75", 22, anchor="start"),
    ]
    for tick in range(50, 101, 10):
        x = a + (tick - 50) * (b - a) / 50
        s += [line(x, 64, x, 280, "#d4d9de"), line(x, 280, x, 286), text(x, 310, f"{tick}%", 21)]
    s.append(line(a, 280, b, 280))
    for j, (label, group) in enumerate(groups):
        y = 96 + 74 * j
        s += [
            text(27, y - 4, label, 21, anchor="start"),
            text(27, y + 22, f"n = {len(group)}", 20, MUTED, anchor="start"),
        ]
        points = {}
        for t in (50, 75):
            changes = [[r[f"{seed}_{t}_gain"] - r[f"{seed}_{t}_loss"] for seed in ("H1", "H2")] for r in group]
            up = sum(min(pair) > 0 for pair in changes)
            down = sum(max(pair) < 0 for pair in changes)
            print(label, t, up, "both up,", down, "both down,", len(group) - up - down, "other")
            pct = up / len(group)
            assert 0.5 <= pct <= 1
            points[t] = a + (2 * pct - 1) * (b - a)
            offset, anchor, color = (16, "start", BLUE) if t == 50 else (-16, "end", INK)
            # Knock out guide lines behind labels, leaving the points visible.
            x = points[t]
            s.append(f'<rect x="{x + (11 if t == 50 else -155):g}" y="{y - 14}" width="144" height="28" fill="white"/>')
            s.append(text(x + offset, y + 7, f"{pct:.1%} ({up})", 22, color, anchor))
        s += [
            line(points[75] + 6, y, points[50], y, "#7f888e", 1.6),
            marker(points[75], y, 75),
            marker(points[50], y, 50),
        ]
    s.append(text((a + b) / 2, 352, "两个种子下命中数均增加的图像占比", 22))
    chart(
        "stage-hits",
        "Q9-D 与全图 640 的逐图比较",
        "圆点和方框表示两个 IoU 阈值下的占比，括号内为图像数。",
        378,
        s,
        write,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot", action="store_true")
    options = parser.parse_args()
    data, case, info = read_inputs()
    draw_window(case, info, options.plot)
    draw_hits(data, options.plot)
