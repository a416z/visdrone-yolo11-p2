"""Check paired scores and timings. Pass --plot to rebuild the README chart."""

import csv
import json
import math
import statistics
import sys
from pathlib import Path

D = Path(__file__).resolve().parent
with (D / "scores.csv").open() as f:
    rows = {
        (r["variant"], r["seed"]): {k: float(v) for k, v in r.items() if k not in ("seed", "variant")}
        for r in csv.DictReader(f)
    }
assert len(rows) == 27
for (key, seed), row in rows.items():
    if seed == "mean":
        for metric, val in row.items():
            assert math.isclose(val, statistics.mean(rows[key, s][metric] for s in ("H1", "H2")), abs_tol=1e-10)
for seed in ("H1", "H2"):
    for key, ms in json.loads((D / seed / "pipeline.json").read_text()).items():
        assert len(ms) == 548 and all(math.isfinite(v) and v > 0 for v in ms)
        p95 = statistics.quantiles(ms, n=100, method="inclusive")[94]
        r = rows[key, seed]
        scores = [r[k] for k in ("AP_S", "AP_tiny", "AP_all", "AP_L")]
        checks = [a >= b for a, b in zip(scores, [14.5, 9, 21, 38.727])] + [p95 <= 12]
        assert all(checks) == ((key, seed) != ("E", "H1"))
        print(seed, key, *(f"{a:.3f}" for a in scores), f"P95 {p95:.2f} ms", checks)

if "--plot" in sys.argv:
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1080 408" width="1080" height="408" '
        'role="img" aria-labelledby="heading detail">',
        '<title id="heading">VisDrone 验证集上不同输入策略的分尺度 AP</title>',
        '<desc id="detail">同一组 H 权重，548 张图像，两个种子的平均精度。小目标和大目标共享从零开始的纵轴。</desc>',
        '<style>text{font-family:"Times New Roman","Liberation Serif","Noto Serif CJK SC","Noto Serif SC",'
        '"Songti SC",SimSun,serif;font-variant-numeric:tabular-nums}</style>',
        '<rect width="1080" height="408" fill="white"/>',
    ]

    def label(x, y, s, size=21):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="#202326" text-anchor="middle">{s}</text>')

    def bar(x, y, width, height, color):
        svg.append(f'<rect x="{x}" y="{y:.2f}" width="{width}" height="{height:.2f}" fill="{color}"/>')

    label(64, 36, "AP (%)")
    palette = ("#2c5574", "#acb8be")
    for col, name in enumerate(("小目标", "大目标")):
        x = 400 + col * 164
        bar(x, 18, 27, 17, palette[col])
        label(x + 76, 35, name)
    for tick in range(0, 41, 10):
        y = 350 - tick * 6.6
        label(51, y + 7, tick)
        bar(81, y, 961, 1, "#d5d9dc")
    for i, (key, name) in enumerate(
        [
            ("base", "全图 640"),
            ("1024", "全图 1024"),
            ("predcrop", "Q8 固定象限"),
            ("D", "Q9-D 滑动选区"),
        ]
    ):
        x = 201 + i * 240
        label(x, 388, name, 23)
        for col, m in enumerate(("AP_S", "AP_L")):
            value = rows[key, "mean"][m]
            height = value * 6.6
            cx = x + (col - 0.5) * 90
            bar(cx - 36, 350 - height, 72, height, palette[col])
            label(cx, 339 - height, f"{value:.3f}", 21)
    bar(80, 65, 1.2, 286, "#202326")
    bar(80, 350, 962, 1.2, "#202326")
    svg.append("</svg>")
    (D.parents[1] / "docs/q9.svg").write_bytes(("\n".join(svg) + "\n").encode())
