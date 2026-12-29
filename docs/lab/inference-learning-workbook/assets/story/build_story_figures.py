"""Build the connected learning story's editable figures and static exports.

Requires Pillow, already available in the authoring environment. This script
only writes sibling Mermaid, SVG and PNG files. It does not inspect the lab,
start services, access credentials, or make a network request.
"""

from pathlib import Path
import html
import math
import xml.etree.ElementTree as ET

from PIL import Image, ImageDraw, ImageFont


OUT = Path(__file__).resolve().parent
FONT = "/System/Library/Fonts/Supplemental/Arial.ttf"
INK = "#17344c"
MUTED = "#4d6272"
BLUE = "#1669a4"
GREEN = "#23745d"
PURPLE = "#69518b"
LINE = "#c6d2db"
PALE_BLUE = "#eff6fb"
PALE_GREEN = "#eff8f4"
PALE_NEUTRAL = "#f6f8fa"
FONTS = {}


class Figure:
    def __init__(self, width, height, title, description):
        self.width, self.height = width, height
        self.image = Image.new("RGB", (width, height), "white")
        self.draw = ImageDraw.Draw(self.image)
        self.parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-labelledby="title desc">',
            f'<title id="title">{html.escape(title)}</title>',
            f'<desc id="desc">{html.escape(description)}</desc>',
            '<rect width="100%" height="100%" fill="white"/>',
        ]
        self.text_bounds = []

    def text(self, x, y, text, size=27, color=INK, anchor="start"):
        font = FONTS.setdefault(size, ImageFont.truetype(FONT, size))
        for index, line in enumerate(text.split("\n")):
            yy = y + index * (size + 9)
            bbox = self.draw.textbbox((0, 0), line, font=font)
            width = self.draw.textlength(line, font=font)
            left = x if anchor == "start" else x - width / 2
            self.text_bounds.append((left, yy, left + width, yy + size + 4, line))
            self.draw.text((x, yy), line, font=font, fill=color,
                           anchor="lt" if anchor == "start" else "mt")
            self.parts.append(
                f'<text x="{x}" y="{yy + size * .86}" font-family="Arial, sans-serif" '
                f'font-size="{size}" text-anchor="{anchor if anchor == "start" else "middle"}" '
                f'fill="{color}">{html.escape(line)}</text>'
            )

    def rect(self, x, y, width, height, fill=PALE_BLUE, stroke=LINE):
        self.draw.rounded_rectangle((x, y, x + width, y + height), radius=14,
                                    fill=fill, outline=stroke, width=2)
        self.parts.append(
            f'<rect x="{x}" y="{y}" width="{width}" height="{height}" '
            f'rx="14" fill="{fill}" stroke="{stroke}" stroke-width="2"/>'
        )

    def line(self, points, color=LINE, width=2, arrow=False, dashed=False):
        if dashed:
            for start, end in zip(points, points[1:]):
                dx, dy = end[0] - start[0], end[1] - start[1]
                length = math.hypot(dx, dy)
                for offset in range(0, int(length), 18):
                    stop = min(offset + 10, length)
                    self.draw.line((start[0] + dx * offset / length,
                                    start[1] + dy * offset / length,
                                    start[0] + dx * stop / length,
                                    start[1] + dy * stop / length), fill=color, width=width)
        else:
            self.draw.line(points, fill=color, width=width, joint="curve")
        coordinates = " ".join(f"{x},{y}" for x, y in points)
        dash = ' stroke-dasharray="10 8"' if dashed else ""
        self.parts.append(f'<polyline points="{coordinates}" fill="none" stroke="{color}" stroke-width="{width}"{dash}/>')
        if arrow:
            before, tip = points[-2:]
            angle = math.atan2(tip[1] - before[1], tip[0] - before[0])
            triangle = [tip,
                        (tip[0] - 15 * math.cos(angle - .45), tip[1] - 15 * math.sin(angle - .45)),
                        (tip[0] - 15 * math.cos(angle + .45), tip[1] - 15 * math.sin(angle + .45))]
            self.draw.polygon(triangle, fill=color)
            polygon = " ".join(f"{x:.2f},{y:.2f}" for x, y in triangle)
            self.parts.append(f'<polygon points="{polygon}" fill="{color}"/>')

    def node(self, x, y, title, body, width=300, height=120, fill=PALE_BLUE):
        self.rect(x, y, width, height, fill)
        self.text(x + width / 2, y + 20, title, 29, anchor="middle")
        self.text(x + width / 2, y + 68, body, 25, MUTED, "middle")

    def save(self, stem, mermaid):
        for left, top, right, bottom, label in self.text_bounds:
            if left < 15 or right > self.width - 15 or top < 10 or bottom > self.height - 10:
                raise ValueError(f"Text outside figure {stem}: {label!r}")
        svg = "\n".join(self.parts + ["</svg>"]) + "\n"
        ET.fromstring(svg)
        (OUT / f"{stem}.svg").write_text(svg, encoding="utf-8")
        (OUT / f"{stem}.mmd").write_text(mermaid.strip() + "\n", encoding="utf-8")
        self.image.save(OUT / f"{stem}.png")


def question_paths():
    f = Figure(1400, 1310, "One application, three different paths",
               "Model traffic goes through Envoy, which consults Semantic Router before contacting Gemini. Startup goes through Docker. Administration addresses an already-running Router.")
    f.text(50, 35, "One application, three different paths", 41)
    f.text(50, 100, "Ask a model, start the system, or manage the running Router.", 28, MUTED)
    f.text(50, 170, "1. Ask the model", 30, BLUE)
    f.node(50, 230, "Support app", "A user question")
    f.node(550, 230, "Envoy", "Traffic HTTP 8899")
    f.node(1050, 230, "Gemini", "Generation HTTPS 443")
    f.line([(350, 267), (550, 267)], BLUE, 3, True)
    f.line([(550, 322), (350, 322)], GREEN, 3, True)
    f.text(450, 205, "request / reply", 24, MUTED, "middle")
    f.line([(850, 267), (1050, 267)], BLUE, 3, True)
    f.line([(1050, 322), (850, 322)], GREEN, 3, True)
    f.text(950, 205, "request / reply", 24, MUTED, "middle")
    f.node(550, 445, "Semantic Router", "Routing policy")
    f.line([(640, 350), (640, 445)], BLUE, 3, True)
    f.line([(760, 445), (760, 350)], GREEN, 3, True)
    f.text(885, 376, "consult policy\nExtProc 50051", 24, MUTED)
    f.text(50, 600, "Envoy contacts the model. The Router supplies policy and response processing.", 27)
    f.line([(50, 660), (1350, 660)])
    f.text(50, 700, "2. Start the system", 30, BLUE)
    f.node(50, 760, "You use the CLI", "serve")
    f.node(550, 760, "Docker engine", "Container lifecycle")
    f.node(1050, 760, "Containers start", "Router, Envoy, storage")
    f.line([(350, 820), (550, 820)], BLUE, 3, True)
    f.line([(850, 820), (1050, 820)], BLUE, 3, True)
    f.text(50, 920, "3. Inspect or configure the running Router", 30, BLUE)
    f.node(50, 980, "You use admin tools", "curl / config plan")
    f.node(550, 980, "Router management", "HTTP 8080")
    f.line([(350, 1040), (550, 1040)], BLUE, 3, True)
    f.text(1030, 1002, "Separate administrative API\nAvailable after startup", 26, MUTED, "middle")
    f.text(50, 1155, "The same CLI can talk to different systems for different jobs.", 28)
    f.text(50, 1210, "This is our legacy Envoy lab design. Management could also be proxied deliberately.", 25, MUTED)
    f.text(50, 1260, "Conceptual illustration. It does not report that any service is running now.", 23, MUTED)
    f.save("three-question-paths", """
flowchart TB
    subgraph MODEL[1. Ask the model]
        A[Support app] -->|HTTP 8899| E[Envoy]
        E <-->|ExtProc 50051: policy| R[Semantic Router]
        E <-->|HTTPS 443: generation| G[Gemini]
    end
    subgraph START[2. Start the system]
        S[You use CLI serve] --> D[Docker engine]
        D --> C[Start Router, Envoy and required storage containers]
    end
    subgraph MANAGE[3. Manage an already-running Router]
        O[You use CLI or HTTP client] -->|Management HTTP 8080| M[Router management API]
    end
""")


def evidence_ladder():
    f = Figure(1400, 1220, "Ask a stronger question at each checkpoint",
               "Five evidence checkpoints distinguish software presence, process state, management health, real model generation, and retained object retrieval. Passing one does not prove the next.")
    f.text(50, 35, "Ask a stronger question at each checkpoint", 39)
    f.text(50, 100, "Phase 0 builds the map. Phase 1 tests what the system can actually do.", 27, MUTED)
    f.text(130, 180, "Checkpoint", 26, MUTED)
    f.text(550, 180, "What it establishes", 26, MUTED)
    f.text(1000, 180, "What remains unknown", 26, MUTED)
    rows = [
        ("Image is present", "image inspection", "Software package\nis available locally.", "Has a container\nbeen started?"),
        ("Container is running", "container inventory", "Its main process\nis running.", "Is the application\nready to respond?"),
        ("Management answers", "HTTP health probe", "That management\nendpoint answered.", "Can the model path\ngenerate an answer?"),
        ("A model answer arrives", "real generation request", "That model request\nsucceeded.", "Was that response\nretained in storage?"),
        ("Saved ID can be read", "exact stored-object lookup", "That response was\nretained and retrieved.", "This still does not prove\na cache hit or KV reuse."),
    ]
    for index, (title, command, established, unknown) in enumerate(rows):
        y = 240 + index * 160
        color = BLUE if index < 3 else PURPLE
        f.text(65, y + 5, str(index + 1), 32, color)
        f.text(130, y + 6, title, 27, color)
        f.text(130, y + 61, command, 24, MUTED)
        f.text(550, y + 6, established, 27)
        f.text(1000, y + 6, unknown, 26, MUTED)
        f.line([(50, y + 132), (1350, y + 132)], LINE, 2)
        if index < 4:
            f.line([(75, y + 55), (75, y + 145)], color, 2, True)
    f.text(50, 1080, "Passing one checkpoint never proves the next one passed.", 30)
    f.text(50, 1132, "Ask which boundary your evidence crossed before deciding what to test or repair next.", 26, MUTED)
    f.text(50, 1180, "Conceptual evidence guide. These are questions to verify, not reported test results.", 23, MUTED)
    f.save("evidence-ladder", """
flowchart TD
    A[Image present: package exists, runtime unknown]
    B[Container running: main process exists, readiness unknown]
    C[Management answers: endpoint works, generation unknown]
    D[Real model answer: request succeeded, retention unknown]
    E[Saved response ID can be read: object retained, caching and KV reuse unproven]
    A -->|Test process state| B
    B -->|Test management endpoint| C
    C -->|Send a real model request| D
    D -->|Read the exact saved object| E
""")


def learning_story():
    f = Figure(1420, 920, "The same application leads us to deeper questions",
               "Phase 0 makes a system passport, Phase 1 follows and operates a request, Phase 2 adds model choices, and later phases study inference engines. Phases 0 and 1 are the current rewrite focus, not claimed completed work.")
    f.text(50, 35, "The same application leads us to deeper questions", 38)
    f.text(50, 100, "We keep one support-assistant use case while changing the question we ask.", 27, MUTED)
    f.text(50, 180, "Begin with these two chapters", 27, BLUE)
    f.line([(50, 225), (690, 225)], BLUE, 3)
    f.text(730, 180, "Then deepen the same story", 27, MUTED)
    f.line([(730, 225), (1370, 225)], LINE, 2)
    columns = [
        (50, "Phase 0", "Know what exists", "Explain the machine,\ncomponents and ports.\n\nCarry a system passport.", PALE_BLUE),
        (390, "Phase 1", "Follow one request", "Ask a real model.\nOperate the gateway.\n\nRecover one failure.", PALE_BLUE),
        (730, "Phase 2", "Add a choice", "Predict which model\nshould handle a prompt.\n\nTest the routing policy.", PALE_NEUTRAL),
        (1070, "Phase 3 onward", "Open the engine", "Study tokens and KV,\nattention and scheduling.\n\nCompare engines.", PALE_NEUTRAL),
    ]
    # Narrow outer columns slightly to leave generous page margins.
    for x, phase, title, body, fill in columns:
        width = 300
        f.rect(x, 285, width, 390, fill)
        f.text(x + width / 2, 315, phase, 26, BLUE if x < 730 else MUTED, "middle")
        f.text(x + width / 2, 380, title, 27, INK, "middle")
        f.text(x + width / 2, 445, body, 24, MUTED, "middle")
    for start, end in ((350, 390), (690, 730), (1030, 1070)):
        f.line([(start, 480), (end, 480)], BLUE if start < 700 else LINE, 3, True)
    f.text(50, 735, "Each chapter hands a useful explanation and evidence to the next.", 29)
    f.text(50, 790, "Returning after a break means refreshing what may have changed,", 27, MUTED)
    f.text(50, 830, "not discarding what you already understand.", 27, MUTED)
    f.text(50, 882, "Reading order. Highlighted chapters are the starting point, not a completion record.", 23, MUTED)
    f.save("learning-story", """
flowchart LR
    A[Phase 0: know what exists and carry a system passport]
    B[Phase 1: follow, operate and recover one real request]
    C[Phase 2 later: choose between models and test policy]
    D[Phase 3 onward: understand and compare inference engines]
    A --> B --> C --> D
    classDef focus fill:#eff6fb,stroke:#1669a4,color:#17344c
    class A,B focus
""")


if __name__ == "__main__":
    question_paths()
    evidence_ladder()
    learning_story()
    print("Wrote three conceptual figure sets: Mermaid, SVG and PNG.")
