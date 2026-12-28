"""Check the per-image comparison and draw both GitHub figures without GPU dependencies."""

import argparse
import csv
import json
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results/q9-val"
INK, MUTED, TEAL, BLUE = "#102d48", "#48617a", "#00796c", "#356299"
PAPER, GOLD = "#f5f8fb", "#ffbd54"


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


def text(x, y, value, size=20, color=INK, bold=False, anchor="start"):
    return (
        f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{700 if bold else 400}" '
        f'text-anchor="{anchor}">{escape(str(value))}</text>'
    )


def rect(x, y, w, h, color, r=0):
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{color}"/>'


def chart(name, title, description, height, layers, write):
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="{height}" viewBox="0 0 1080 {height}" '
        'role="img" aria-labelledby="heading detail">',
        f'<title id="heading">{escape(title)}</title><desc id="detail">{escape(description)}</desc>',
        '<style>text{font-family:"Segoe UI","Microsoft YaHei","PingFang SC","Noto Sans CJK SC",sans-serif;'
        "font-variant-numeric:tabular-nums}</style>",
        rect(0, 0, 1080, height, PAPER, 18),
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
    top = max(map(max, counts))
    j, i = next((j, i) for j, line in enumerate(counts) for i, n in enumerate(line) if n == top)
    assert abs(x - w * (1 - r) * i / 6) < 1 and abs(y - h * (1 - r) * j / 6) < 1
    title = "49 个候选位置，只放大一个窗口"
    s = [
        text(36, 48, title, 30, INK, True),
        text(1044, 46, f"VisDrone val   /   H1   /   #{row['index']:04}", 19, MUTED, False, "end"),
        text(36, 100, "候选窗口内的小框数", 22, INK, True),
        text(512, 100, "原图中的选区与预测中心分布", 22, INK, True),
    ]
    for iy, line in enumerate(counts):
        for ix, n in enumerate(line):
            chosen = (iy, ix) == (j, i)
            fill = (
                GOLD if chosen else ("#dfeaf3", "#b5d6df", "#71b7b4", "#248781", "#105c61")[min(4, n * 5 // (top + 1))]
            )
            a, b = 36 + 64 * ix, 120 + 42 * iy
            s += [
                rect(a, b, 60, 38, fill, 5),
                text(a + 30, b + 26, n, 20, INK if chosen or n * 5 // (top + 1) < 3 else "white", True, "middle"),
            ]
    # The dot area encodes the count in one 30 x 30 image cell. No source pixels or GT positions.
    a, b, scale = 512, 120, 0.55
    s.append(rect(a, b, w * scale, h * scale, INK, 8))
    for ix in range(1, 32):
        s.append(rect(a + ix * 16.5, b, 0.55, 297, "#28465d"))
    for iy in range(1, 18):
        s.append(rect(a, b + iy * 16.5, 528, 0.55, "#28465d"))
    for iy, line in enumerate(meta["spatial"]):
        for ix, n in enumerate(line):
            if n:
                s.append(
                    f'<circle cx="{a + (ix + 0.5) * 16.5}" cy="{b + (iy + 0.5) * 16.5}" r="{2.1 * n**0.5:.2f}" fill="#86eee0"/>'
                )
    for inset, style in [
        (0, f'stroke="{GOLD}" stroke-width="3"'),
        (0.025, 'stroke="white" stroke-width="1.5" stroke-dasharray="6 4"'),
    ]:
        s.append(
            f'<rect x="{a + (x + w * inset) * scale:.2f}" y="{b + (y + h * inset) * scale:.2f}" width="{w * (r - 2 * inset) * scale:.2f}" '
            f'height="{h * (r - 2 * inset) * scale:.2f}" fill="none" {style}/>'
        )
    s += [
        text(532, 154, f"{w} × {h} px", 18, "#bed6e9"),
        text(36, 452, f"第 {j + 1} 行第 {i + 1} 列，覆盖 {top} 个预测中心", 20, TEAL, True),
        text(512, 452, "金框为裁剪区，虚线内计数，圆点越大越密集", 19, MUTED),
        rect(36, 477, 1008, 1, "#cbd8e2"),
    ]
    base, gain, loss = (row["H1_50_" + k] for k in ("base", "gain", "loss"))
    s += [
        text(36, 526, "小目标命中数", 22, INK, True),
        text(220, 528, f"{base} → {base + gain - loss}", 32, TEAL, True),
        text(470, 526, f"新增 {gain} 个，丢失 {loss} 个", 22, INK, True),
        text(1042, 526, "IoU ≥ 0.50", 20, MUTED, False, "end"),
    ]
    chart("stage-window", title, "左图每格是一个候选窗口，右图为同一张图的预测密度和选中的裁剪范围。", 558, s, write)


def draw_hits(rows, write):
    title = "两次都检出更多小目标的图像占比"
    s = [text(36, 48, title, 28, INK, True), text(1044, 47, "Q9-D  对比  全图 640", 20, MUTED, False, "end")]
    groups = [
        ("含小目标的图像", [r for r in rows if r["small"]]),
        ("密集图  ·  至少 67 个", [r for r in rows if r["small"] >= 67]),
        ("其余图  ·  1–66 个", [r for r in rows if 0 < r["small"] < 67]),
    ]
    for j, (title_group, group) in enumerate(groups):
        y = 94 + 106 * j
        s += [text(36, y + 30, title_group, 21, INK, True), text(36, y + 61, f"{len(group)} 张", 19, MUTED)]
        for k, (t, color) in enumerate([(50, TEAL), (75, BLUE)]):
            yy = y + k * 37
            changes = [[r[f"{seed}_{t}_gain"] - r[f"{seed}_{t}_loss"] for seed in ("H1", "H2")] for r in group]
            up = sum(min(pair) > 0 for pair in changes)
            down = sum(max(pair) < 0 for pair in changes)
            print(title_group, t, up, "both up,", down, "both down,", len(group) - up - down, "other")
            pct = up / len(group)
            s += [
                text(285, yy + 17, f"IoU ≥ {t / 100:.2f}", 19, MUTED),
                rect(419, yy, 422, 19, "#dbe4ed", 4),
                rect(419, yy, round(422 * pct, 2), 19, color, 4),
                text(865, yy + 17, f"{up} 张", 19, INK),
                text(1040, yy + 18, f"{pct:.1%}", 22, color, True, "end"),
            ]
        if j < 2:
            s.append(rect(36, y + 80, 1008, 1, "#ccd9e3"))
    s.append(text(36, 413, "各行从 0 到 100%。灰色部分包括命中数持平、减少或两个种子变化方向不同的图像。", 18, MUTED))
    chart("stage-hits", title, "按原图有效小目标数分组。同一张图在 H1、H2 下都净增命中才计入有色部分。", 442, s, write)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot", action="store_true")
    options = parser.parse_args()
    data, case, info = read_inputs()
    draw_window(case, info, options.plot)
    draw_hits(data, options.plot)
