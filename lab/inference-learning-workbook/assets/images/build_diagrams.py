"""Regenerate the lesson's technical illustrations using Pillow and SVG.

Run from any directory: python /absolute/path/to/build_diagrams.py
Requires Pillow. No network, lab processes, or external renderers are used.
Mermaid files preserve the same semantics in a widely editable text format.
"""
from pathlib import Path
import html
import math
from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).resolve().parent
FONT = "/System/Library/Fonts/Supplemental/Arial.ttf"
INK = "#15314b"
MUTED = "#4d6174"
BLUE = "#1766a5"
GREEN = "#19725a"
ORANGE = "#a85f13"


class Figure:
    def __init__(self, width, height):
        self.w, self.h = width, height
        self.image = Image.new("RGB", (width, height), "white")
        self.draw = ImageDraw.Draw(self.image)
        self.svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">', '<rect width="100%" height="100%" fill="white"/>']

    def text(self, x, y, value, size=24, fill=INK, anchor="middle"):
        font = ImageFont.truetype(FONT, size)
        for n, line in enumerate(value.split("\n")):
            yy = y + n * (size + 7)
            self.draw.text((x, yy), line, font=font, fill=fill, anchor={"middle": "mt", "start": "lt", "end": "rt"}[anchor])
            self.svg.append(f'<text x="{x}" y="{yy + size * 0.86}" text-anchor="{anchor}" font-family="Arial, sans-serif" font-size="{size}" fill="{fill}">{html.escape(line)}</text>')

    def rect(self, x, y, w, h, fill="#eef5fc", stroke="#bad1e5"):
        self.draw.rounded_rectangle((x, y, x + w, y + h), radius=15, fill=fill, outline=stroke, width=2)
        self.svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="15" fill="{fill}" stroke="{stroke}" stroke-width="2"/>')

    def line(self, points, color=BLUE, width=3, dashed=False, arrow=False):
        if dashed:
            for a, b in zip(points, points[1:]):
                dx, dy = b[0] - a[0], b[1] - a[1]
                length = math.hypot(dx, dy)
                for start in range(0, int(length), 17):
                    end = min(start + 9, length)
                    self.draw.line((a[0] + dx * start / length, a[1] + dy * start / length, a[0] + dx * end / length, a[1] + dy * end / length), fill=color, width=width)
        else:
            self.draw.line(points, fill=color, width=width, joint="curve")
        coords = " ".join(f"{x},{y}" for x, y in points)
        dash = ' stroke-dasharray="9 8"' if dashed else ""
        self.svg.append(f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="{width}"{dash}/>')
        if arrow:
            a, b = points[-2:]
            angle = math.atan2(b[1] - a[1], b[0] - a[0])
            head = [b, (b[0] - 15 * math.cos(angle - 0.45), b[1] - 15 * math.sin(angle - 0.45)), (b[0] - 15 * math.cos(angle + 0.45), b[1] - 15 * math.sin(angle + 0.45))]
            self.draw.polygon(head, fill=color)
            hp = " ".join(f"{x:.2f},{y:.2f}" for x, y in head)
            self.svg.append(f'<polygon points="{hp}" fill="{color}"/>')

    def save(self, stem):
        self.image.save(OUT / f"{stem}.png")
        (OUT / f"{stem}.svg").write_text("\n".join(self.svg + ["</svg>"]) + "\n")


def request_sequence():
    f = Figure(1600, 1100)
    f.text(50, 30, "One chat request through Semantic Router", 38, anchor="start")
    f.text(50, 86, "Request path only. Supporting storage omitted. | Phase 1, Lab 2 | 19 November 2026", 24, MUTED, "start")
    participants = [(160, "Your client\nMac terminal"), (580, "Envoy\nHTTP :8899"), (1000, "Semantic Router\nExtProc :50051"), (1420, "Google Gemini\nHTTPS :443")]
    for x, label in participants:
        f.rect(x - 140, 140, 280, 90)
        f.text(x, 155, label, 23)
        f.line([(x, 230), (x, 992)], "#b9c9d8", 2, dashed=True)
    arrows = [
        (0, 1, "1  Chat request\nmodel=auto", False),
        (1, 2, "2  ExtProc request inspection", False),
        (2, 1, "3  default-route selects\ngemini-lab", True),
        (1, 3, "4  Google request: model=gemini-2.5-flash-lite", False),
        (3, 1, "5  Generated answer and token usage", True),
        (1, 2, "6  Process response", False),
        (2, 1, "7  Validate and attach\nrouting metadata", True),
        (1, 0, "8  HTTP 200\nSR backend connected.", True),
    ]
    for n, (src, dst, label, dashed) in enumerate(arrows):
        x1, x2 = participants[src][0], participants[dst][0]
        y = 310 + n * 92
        f.text((x1 + x2) / 2, y - (63 if "\n" in label else 39), label, 22, INK)
        f.line([(x1, y), (x2, y)], GREEN if dashed else BLUE, 3, dashed, True)
    f.text(50, 1030, "Technical illustration reconstructed from learner observations. Not a screenshot.", 20, MUTED, "start")
    f.save("request-sequence")


def configuration_lifecycle_detailed():
    f = Figure(1600, 1120)
    f.text(45, 30, "Source, candidate, and serving configuration", 38, anchor="start")
    f.text(45, 86, "Archived conceptual view prepared before the preview. See the primary figure for current evidence.", 24, MUTED, "start")
    top = [
        (30, "Source YAML", "config.flashlite.yaml"),
        (345, "CLI serve", "Materializes the\nruntime document"),
        (660, "Persisted runtime", "YAML file mounted\ninside the container"),
        (975, "Router startup", "Reads configuration\nand binds its port"),
        (1290, "Serving process", "Management API\nlistens on 8080"),
    ]
    for x, title, body in top:
        f.rect(x, 175, 280, 170)
        f.text(x + 140, 195, title, 25, BLUE)
        f.text(x + 140, 247, body, 21)
    for i in range(4):
        f.line([(top[i][0] + 280, 260), (top[i + 1][0], 260)], arrow=True)
    f.rect(30, 510, 370, 160, "#fff7eb", "#e5c7a0")
    f.text(215, 532, "Separate candidate YAML", 25, ORANGE)
    f.text(215, 585, "Proposed management port\n9080", 23)
    f.line([(170, 345), (170, 510)], arrow=True)
    f.text(185, 402, "Copy and edit", 21, MUTED, "start")
    f.rect(530, 510, 450, 160, "#eef9f4", "#afcebf")
    f.text(755, 532, "config plan", 27, GREEN)
    f.text(755, 584, "Compares proposed and current\nconfiguration", 23)
    f.line([(400, 590), (530, 590)], arrow=True)
    f.line([(800, 345), (800, 510)], arrow=True)
    f.text(820, 398, "Persisted\nconfig view", 21, MUTED, "start")
    f.rect(1130, 510, 430, 160, "#f5f3fc", "#cfc6e7")
    f.text(1345, 532, "Possible later step", 25, "#665085")
    f.text(1345, 585, "Apply changes and restart", 23)
    f.line([(980, 590), (1130, 590)], ORANGE, dashed=True, arrow=True)
    f.text(1055, 680, "Future\naction", 20, ORANGE)
    f.rect(1130, 810, 430, 140, "#f5f3fc", "#cfc6e7")
    f.text(1345, 833, "Future serving process", 25, "#665085")
    f.text(1345, 885, "Uses the activated port", 23)
    f.line([(1345, 670), (1345, 810)], ORANGE, dashed=True, arrow=True)
    f.rect(30, 810, 950, 140, "#f8fafc", "#d4dde6")
    f.text(55, 833, "Planning alone does not change the listening port.", 25, INK, "start")
    f.text(55, 880, "A persisted configuration response is not an unconditional\ndump of the process's in-memory serving settings.", 23, MUTED, "start")
    f.text(45, 1005, "Port key: global.services.management_api.port", 23, MUTED, "start")
    f.text(45, 1050, "Conceptual technical illustration. Not a screenshot or evidence of an executed change.", 20, MUTED, "start")
    f.save("configuration-lifecycle-detailed")


def configuration_lifecycle():
    f = Figure(1600, 1010)
    f.text(45, 30, "A proposed port is not a running port", 40, anchor="start")
    f.text(45, 90, "Phase 1, Lab 3 | Validation and plan completed. Activation has not been performed.", 25, MUTED, "start")
    panels = [(45, "1  Running now", "#eef9f4", "#afcebf", GREEN), (585, "2  Preview the proposal", "#eef5fc", "#bad1e5", BLUE), (1125, "3  Activate later", "#fff7eb", "#e5c7a0", ORANGE)]
    for x, title, bg, border, color in panels:
        f.rect(x, 200, 430, 560, bg, border)
        f.text(x + 215, 230, title, 29, color)
    f.text(260, 310, "Router management port", 25)
    f.text(260, 355, "8080", 58, GREEN)
    f.text(260, 450, "Health probe: HTTP 200\nDocker binding: 8080\n\nThe running service remains\non its existing port.", 25)
    f.text(800, 310, "Separate proposed file", 25)
    f.text(800, 355, "9080", 58, BLUE)
    f.text(800, 450, "validate: valid\nplan: valid=true\nchanged=true\n\nPreview only.\nNothing activated.", 25)
    f.text(1340, 310, "Not done", 40, ORANGE)
    f.text(1340, 400, "Activate configuration\nand recreate/restart the stack.\n\nThen check the new listener\nand Docker port mapping.\n\nThis is a future action.", 24)
    f.line([(475, 480), (585, 480)], arrow=True)
    f.text(530, 390, "Inspect\nonly", 20, MUTED)
    f.line([(1015, 480), (1125, 480)], ORANGE, dashed=True, arrow=True)
    f.text(1070, 390, "Future\naction", 20, ORANGE)
    f.rect(45, 810, 1510, 110, "#f8fafc", "#d4dde6")
    f.text(75, 831, "validate = check the blueprint      plan = preview its effect      activation = change the running system", 27, INK, "start")
    f.text(75, 877, "The validated 9080 proposal did not change the live 8080 listener or its published port.", 25, MUTED, "start")
    f.text(45, 955, "Technical illustration from learner observations. The third state is explicitly future, not executed.", 20, MUTED, "start")
    f.save("configuration-lifecycle")


def architecture_with_storage():
    f = Figure(1600, 1240)
    f.text(45, 30, "The request path and supporting storage", 38, anchor="start")
    f.text(45, 86, "Observed request hops plus a Redis connection verified by Router startup logs", 24, MUTED, "start")
    nodes = [(70, 225, "Your client", "Mac terminal"), (610, 225, "Envoy", "HTTP :8899\nApp network only"), (1160, 225, "Google Gemini", "HTTPS :443"), (610, 565, "Semantic Router", "ExtProc :50051\nApp + data networks"), (1160, 565, "Redis", "Storage :6379\nData network only")]
    for x, y, title, body in nodes:
        f.rect(x, y, 360, 170, "#fff7eb" if title == "Redis" else "#eef5fc")
        f.text(x + 180, y + 25, title, 28)
        f.text(x + 180, y + 80, body, 24, MUTED)
    f.line([(430, 270), (610, 270)], arrow=True)
    f.line([(610, 330), (430, 330)], GREEN, arrow=True)
    f.text(520, 200, "Chat / reply", 22, MUTED)
    f.line([(970, 270), (1160, 270)], arrow=True)
    f.line([(1160, 330), (970, 330)], GREEN, arrow=True)
    f.text(1065, 180, "HTTPS model\nrequest / reply", 22, MUTED)
    f.line([(735, 395), (735, 565)], arrow=True)
    f.line([(845, 565), (845, 395)], GREEN, arrow=True)
    f.text(885, 440, "ExtProc\ninspection", 21, MUTED, "start")
    f.line([(970, 650), (1160, 650)], GREEN, dashed=True, arrow=True)
    f.text(1065, 760, "Responses API storage\nStartup connection verified\nredis_store_initialized", 23, GREEN)
    f.rect(70, 890, 1450, 100, "#f8fafc", "#d4dde6")
    f.text(100, 910, "Startup initialized Redis response storage. This does not establish a Redis operation on every chat request.", 22, INK, "start")
    f.text(100, 949, "Response cache defaults to memory. Redis storage here is unrelated to an inference engine's KV cache.", 22, MUTED, "start")
    f.text(70, 1020, "App network connects Envoy and Semantic Router.", 23, MUTED, "start")
    f.text(70, 1063, "Data network connects Semantic Router and Redis. Exact lab names are in the reproducibility appendix.", 23, MUTED, "start")
    f.text(70, 1120, "Three running stack containers: Envoy, Router, and Redis. Dashboard is absent in this minimal stack.", 23, INK, "start")
    f.text(45, 1185, "Technical illustration, not a screenshot. Dashed storage link is startup evidence, not a traced per-chat operation.", 20, MUTED, "start")
    f.save("architecture-with-storage")


if __name__ == "__main__":
    request_sequence()
    configuration_lifecycle_detailed()
    configuration_lifecycle()
    architecture_with_storage()
