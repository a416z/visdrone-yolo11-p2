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
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 310" width="1000" height="310" font-family="Arial, Microsoft YaHei, sans-serif">',
        "<title>VisDrone val · 两个随机种子的分尺度 AP 均值</title>",
        '<rect width="1000" height="310" rx="18" fill="#f4f7fb"/>',
    ]

    def label(x, y, s, color="#17314a", bold=500, sz=21):
        svg.append(f'<text x="{x}" y="{y}" font-size="{sz}" font-weight="{bold}" fill="{color}">{s}</text>')

    label(32, 44, "输入策略", bold=700)
    label(248, 44, "小目标 AP", bold=700)
    label(630, 44, "大目标 AP", bold=700)
    for i, (k, name) in enumerate(
        [("base", "全图 640"), ("1024", "全图 1024"), ("predcrop", "Q8 · 固定象限"), ("D", "Q9-D · 滑动选区")]
    ):
        y = 90 + i * 52
        color = ["#627d98", "#627d98", "#627d98", "#00766b"][i]
        if i == 3:
            svg.append('<rect x="15" y="215" width="970" height="47" rx="9" fill="#dbf3eb"/>')
        label(32, y, name, color, 700)
        for x, m in [(248, "AP_S"), (630, "AP_L")]:
            v = rows[k, "mean"][m]
            svg.append(
                f'<rect x="{x}" y="{y - 16}" width="220" height="16" rx="4" fill="#dbe3ed"/><rect x="{x}" y="{y - 16}" width="{v * 5.5:.3f}" height="16" rx="4" fill="{color}"/>'
            )
            label(x + 232, y, f"{v:.3f}%", color, 700)
    label(32, 292, "VisDrone2019-DET val   /   548 张图像   /   双种子均值   /   两列刻度均为 0–40%", sz=17)
    svg.append("</svg>")
    (D.parents[1] / "docs/q9.svg").write_text("\n".join(svg) + "\n", encoding="utf8")
