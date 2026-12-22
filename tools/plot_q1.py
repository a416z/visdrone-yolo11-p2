"""Render paired small-object AP changes on a common scale with a marked zero."""

from statistics import mean

if __package__:
    from .verify_q1 import ROOT, verify
else:
    from verify_q1 import ROOT, verify


def render(delta):
    ink, muted, blue, orange = "#172e48", "#45607b", "#006780", "#b74816"
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="618" viewBox="0 0 1040 618" role="img" aria-labelledby="title desc">',
        '<title id="title">Q1 相对 H 的逐类小目标 AP 变化（百分点）</title>',
        '<desc id="desc">按两个种子的均值排序。卡车、公交车、行人和汽车均在两个种子下下降。</desc>',
        '<rect width="1040" height="618" rx="16" fill="#f8fafc"/>',
        f'<g font-family="Segoe UI, Microsoft YaHei, sans-serif" fill="{ink}" font-size="17">',
    ]

    def label(x, y, text, color=ink, anchor="start", weight=400, size=17):
        svg.append(
            f'<text x="{x}" y="{y}" fill="{color}" text-anchor="{anchor}" font-weight="{weight}" font-size="{size}">{text}</text>'
        )

    def mark(x, y, seed):
        if seed == 1:
            svg.append(f'<circle cx="{x}" cy="{y}" r="5.5" fill="{blue}"/>')
        else:
            svg.append(f'<path d="M{x} {y - 7} l7 7 -7 7 -7 -7Z" fill="{orange}"/>')

    label(30, 41, "小目标 AP 的逐类变化", weight=700, size=25)
    label(30, 73, "Q1 − H   /   百分点      ·      VisDrone2019-DET val，548 张图像", muted)
    for n, x in enumerate([756, 877], 1):
        mark(x, 48, n)
        label(x + 14, 54, f"种子 {n}")
    label(30, 119, "类别", muted, weight=600)
    label(991, 119, "均值", muted, "end", 600)
    for tick in range(-5, 4):
        x = 654 + tick * 90
        color = "#8295a8" if tick == 0 else "#dce4ec"
        svg.append(f'<path d="M{x} 132 V562" stroke="{color}" stroke-width="1.5"/>')
        label(x, 119, f"{tick / 10:+.1f}" if tick else "0", muted, "middle")
    for i, (cat, values) in enumerate(sorted(delta.items(), key=lambda item: mean(item[1]))):
        y = 154 + i * 43
        label(30, y + 6, cat, weight=600 if i < 2 else 400)
        a, b = [round(654 + v * 900, 2) for v in values]
        svg.append(f'<path d="M{a} {y - 4} L{b} {y + 4}" stroke="#8fa8ba" stroke-width="2"/>')
        mark(a, y - 4, 1)
        mark(b, y + 4, 2)
        label(991, y + 6, f"{mean(values):+.3f}", ink, "end", 600)
    label(30, 596, "每行连接同一类别的两个种子。负值表示加入辅助损失后 AP 下降。", muted, size=16)
    return "\n".join([*svg, "</g>", "</svg>", ""])


if __name__ == "__main__":
    (ROOT / "docs/q1-classes.svg").write_bytes(render(verify()).encode())
