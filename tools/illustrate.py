"""Draw the cover with parallel projection and a deterministic sampled surface."""

from math import exp, sin, cos, pi
from pathlib import Path
import json

INK = "#202821"
RED = "#cf4522"
PAPER = "#faf9f4"


def front():
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 544 410" fill="none" stroke-linejoin="round"><title>A sequence through three layers</title><desc>A conceptual engraving. A line of tokens feeds into a stack of blocks beneath a continuous field of scores.</desc>'
    ]
    pen = svg.append

    def pt(u, v, z=0):
        return (259 + 204 * u - 151 * v, 240 + 79 * u + 78 * v - z)

    def xy(x):
        return "%.2f,%.2f" % x

    def line(pts, col=INK, width=0.9, fill="none", dash="", close=False):
        path = "M" + " ".join(map(xy, pts)) + ("Z" if close else "")
        pen(
            f'<path d="{path}" stroke="{col}" stroke-width="{width}" fill="{fill}" stroke-dasharray="{dash or "none"}"/>'
        )

    def dot(p, r=2, col=INK):
        pen(f'<circle cx="{p[0]}" cy="{p[1]}" r="{r}" fill="{col}"/>')

    def rect(x, y, w, h, z, fill, edge=INK, sw=0.85):
        line(
            [pt(x, y, z), pt(x + w, y, z), pt(x + w, y + h, z), pt(x, y + h, z)],
            edge,
            sw,
            fill,
            close=True,
        )

    def cube(x, y, w, h, z, d, top=PAPER, face=INK, side=PAPER):
        for a, b, f in [
            ((x, y + h), (x + w, y + h), face),
            ((x + w, y), (x + w, y + h), side),
        ]:
            line(
                [pt(*a, z), pt(*b, z), pt(*b, z - d), pt(*a, z - d)],
                INK,
                0.85,
                f,
                close=True,
            )
        rect(x, y, w, h, z, top)

    for a, b in [
        ((-0.22, 1), (1.28, 1)),
        ((1, -0.32), (1, 1.24)),
        ((0, -0.26), (0, 1.21)),
        ((-0.21, 0), (1.3, 0)),
    ]:
        line([pt(*a, 20), pt(*b, 20)], "#8d8b7a", 0.75, dash="2 4")
    for x, y in [(0, 0), (0, 1), (1, 0), (1, 1)]:
        line([pt(x, y, 0), pt(x, y, 213)], "#625e4e", 0.8, dash="3 4")
    for z in (22, 51, 80):
        cube(0, 0, 1, 1, z, 6, PAPER, INK, "#e0dfd5")
        for i in range(52):
            y = i / 52
            line([pt(1, y, z), pt(1, y, z - 6)], INK, 0.45)
        for i in range(1, 13):
            line([pt(i / 13, 0, z), pt(i / 13, 1, z)], INK, 0.62)
        for i in range(1, 11):
            line([pt(0, i / 11, z), pt(1, i / 11, z)], INK, 0.62)
        for j in [0, 2, 3, 4, 6, 9, 10]:
            rect(
                j / 13, 10 / 11, 1 / 13, 1 / 11, z, RED if j in (2, 3, 4) else "#d3d4ca"
            )
    for j in range(8):
        x = j * 0.125 + 0.01
        for k in range(6):
            y = k / 6 + 0.01
            if (j, k) in [(3, 5), (4, 5), (5, 5), (5, 4), (5, 3), (6, 3), (7, 3)]:
                color = RED
            elif (j + 2 * k) % 5 == 0:
                color = "#d4d3c8"
            else:
                color = PAPER
            cube(
                x,
                y,
                0.109,
                0.143,
                102,
                10,
                color,
                RED if color == RED else INK,
                "#e4e3d8",
            )
    for x, y in [(0, 1), (1, 1), (1, 0)]:
        line([pt(x, y, 102), pt(x, y, 163)], INK, 0.85, dash="2 4")

    def wave(x, y):
        return (
            162
            + 87 * exp(-((x - 0.48) ** 2 * 19 + (y - 0.38) ** 2 * 13))
            + 26 * exp(-((x - 0.88) ** 2 * 26 + (y - 0.77) ** 2 * 18))
            + 12 * sin(x * 8 - y * 2) * cos(y * 6)
            + 6 * sin(y * 8 + x * 4)
        )

    def surface(x, y):
        return pt(x, y, wave(x, y))

    count = 32
    # Traverse back to front, hiding the folds obscured by each new row.
    for j in range(count):
        a = j / count
        b = (j + 1) / count
        row = [surface(i / count, a) for i in range(count + 1)]
        nextrow = [surface(i / count, b) for i in range(count + 1)]
        line(row + nextrow[::-1], INK, 0.77, PAPER, close=True)
        for i in range(count):
            if i in (13, 14, 15, 16):
                line(
                    [row[i], row[i + 1], nextrow[i + 1], nextrow[i]],
                    INK,
                    0.72,
                    RED,
                    close=True,
                )
            else:
                line([row[i], nextrow[i]], INK, 0.75)
    for i in [2, 8, 13, 14, 15, 16, 20, 21, 24, 27, 29, 31]:
        u = (i + 0.5) / 32
        p = surface(u, 1)
        h = 26 if i in (13, 14, 15, 16) else 12
        line([p, (p[0], p[1] + h)], RED if h == 26 else INK, 0.8)
        dot((p[0], p[1] + h), 2, RED if h == 26 else INK)
    for x, y in [(47, 81), (495, 330), (47, 330), (495, 81)]:
        line([(x - 4, y), (x + 4, y)], INK, 0.85)
        line([(x, y - 4), (x, y + 4)], INK, 0.85)
    for j in range(6):
        x = 54 + 15 * j
        line([(x, 365), (x, 372)], INK if j < 4 else RED, 10)
    pen("</svg>")
    return "".join(svg)


def timing():
    """Use only the measured medians from the small vLLM comparison."""
    rows = json.loads(
        Path("lab/inference-results/phase05/comparison.json").read_text()
    )["medians"]
    s = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 336" font-family="system-ui,sans-serif" fill="#252720"><title>Median server time to first token by prefix</title>'
    ]

    def text(x, y, t, size=15, fill=INK):
        s.append(f'<text font-size="{size}" x="{x}" y="{y}" fill="{fill}">{t}</text>')

    text(14, 22, "Server time to first token (ms)", 17)
    for i, (k, t) in enumerate([("off", "Cache off"), ("on", "Cache on")]):
        c = INK if not i else RED
        text(487 + i * 115, 22, t, 14, c)
        s.append(
            f'<rect x="{468 + i * 115}" y="11" width="11" height="11" fill="{c}"/>'
        )
    for i, (k, r) in enumerate(rows.items()):
        y = 56 + i * 72
        text(14, y + 9, k.replace("-", " ").capitalize())
        text(14, y + 30, str(r["on"]["prefix_hits"]) + " reused", 13, "#666759")
        for j, mode in enumerate(["off", "on"]):
            v = r[mode]["server_ttft_ms"]
            w = v * 0.188
            color = INK if not j else RED
            s.append(
                f'<rect x="136" y="{y + j * 21 - 4}" width="{w:.2f}" height="12" fill="{color}"/>'
            )
            text(round(146 + w), y + j * 21 + 7, f"{v:,.1f}", 14, color)
    s.append("</svg>")
    return "".join(s)


if __name__ == "__main__":
    Path("art/front.svg").write_text(front())
    Path("art/prefix.svg").write_text(timing())
