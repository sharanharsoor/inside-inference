"""Create the four-panel trace plot, retaining every position count and timing."""

from pathlib import Path
import json


def draw():
    data = {
        s: json.loads(Path(f"lab/inference-results/phase05/{s}.json").read_text())[
            "rows"
        ]
        for s in ("on", "off")
    }
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 468" font-family="system-ui,sans-serif" font-size="14" fill="#262921"><title>Five trials of each prefix scenario</title><desc>Time to first token in milliseconds. Only the warm prompt with caching enabled showed 1,024 hits. Each empty circle is a miss.</desc>'
    ]

    def label(x, y, s, c="#252720", w=400):
        svg.append(f'<text x="{x}" y="{y}" font-weight="{w}" fill="{c}">{s}</text>')

    def line(x, y, x2, y2, color="#d7d6cb"):
        svg.append(f'<path d="M{x} {y} L{x2} {y2}" fill="none" stroke="{color}"/>')

    label(10, 19, "Server time to first token in ms", w=600)
    label(391, 19, "○   Off")
    label(478, 19, "○   On, miss", "#b33719")
    label(596, 19, "●   On, hit", "#b33719")
    for i, case in enumerate(["cold", "warm", "early-change", "unrelated"]):
        a, b = 12 + 354 * (i % 2), 57 + 210 * (i // 2)
        label(a, b, case.replace("-", " ").capitalize(), w=600)
        label(a + 220, b, "Hits   off / on")
        for j in range(4):
            x = a + 31 + 59 * j
            line(x, b + 31, x, b + 163)
            label(x - 7, b + 22, str(j * 1000), "#575c54")
        for j in range(5):
            y = b + 50 + 25 * j
            label(a, y + 1, j + 1)
            hits = []
            for mode, c in [("off", "#232720"), ("on", "#c44320")]:
                entry = next(
                    entry
                    for entry in data[mode]
                    if entry["label"] == f"{j + 1:02}-{case}"
                )
                x = a + 31 + 59 * entry["server_ttft_ms"] / 1000
                n = entry["prefix_hits"]
                hits.append(n)
                yy = y + (-7 if mode == "off" else 2)
                svg.append(
                    f'<circle cx="{x:.2f}" cy="{yy}" r="3.7" stroke="{c}" stroke-width="1.6" fill="{c if n else "#fffefa"}"><title>Trial {j + 1}, {case}, cache {mode}, {n} hits, {entry["server_ttft_ms"]:.2f} ms</title></circle>'
                )
            label(a + 248, y + 1, f"{hits[0]} / {hits[1]}")
        line(a, b + 175, a + 327, b + 175)
    svg.append("</svg>")
    return "".join(svg)
