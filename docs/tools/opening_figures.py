"""Original inline illustrations for the opening chapters. Run with Python 3."""

import json
from html import escape
from pathlib import Path

INK = "#1c302f"
SOFT = "#495956"
TEAL = "#09665e"
RUST = "#a8361b"
PAPER = "#fffefa"
MINT = "#e1f1eb"
ROSE = "#fbe9df"
GOLD = "#f5ebd6"
RULE = "#c6cdc7"
SANS = "Arial, Helvetica, sans-serif"
SERIF = "Georgia, Times New Roman, serif"
MONO = "Menlo, Consolas, monospace"


class Plate:
    """A 600-unit page. Coordinates of text refer to the baseline."""

    def __init__(self, h, title, description):
        self.items = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="600" height="{h}" viewBox="0 0 600 {h}" role="img" aria-labelledby="title desc">',
            f'<title id="title">{escape(title)}</title>',
            f'<desc id="desc">{escape(description)}</desc>',
            f'<rect width="600" height="{h}" fill="{PAPER}"/>',
        ]
        self.add = self.items.append

    def write(self, folder, name):
        (folder / f"{name}.svg").write_text(
            "\n".join(self.items + ["</svg>", ""]), encoding="utf-8"
        )

    def text(
        self, x, y, words, size=20, color=INK, align="middle", font=SANS, bold=False
    ):
        weight = 700 if bold else 400
        self.add(
            f'<text x="{x}" y="{y}" fill="{color}" font-family="{font}" font-weight="{weight}" font-size="{size}" text-anchor="{align}">{escape(str(words))}</text>'
        )

    def label(self, x, y, words, color=SOFT, align="start"):
        self.text(x, y, words, 16, color, align, SANS, True)

    def rect(self, x, y, w, h, fill=PAPER, stroke=RULE, r=7, width=1.5):
        self.add(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{width}"/>'
        )

    def path(self, d, color=INK, width=2, dash="", fill="none"):
        dashed = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(
            f'<path d="{d}" fill="{fill}" stroke="{color}" stroke-linecap="round" stroke-linejoin="round" stroke-width="{width}"{dashed}/>'
        )

    def arrow(self, x, y, end, color=INK, dashed=False):
        self.path(f"M{x} {y} H{end}", color, 2.5, "7 6" if dashed else "")
        dx = 10 if x > end else -10
        self.path(f"M{end + dx} {y - 6} L{end} {y} l{dx} 6", color, 2.5)

    def down(self, x, y, end, color=INK):
        self.path(f"M{x} {y} V{end} m-6 -10 l6 10 l6 -10", color, 2.5)

    def circle(self, x, y, r, fill, stroke="none"):
        self.add(
            f'<circle cx="{x}" cy="{y}" r="{r}" fill="{fill}" stroke="{stroke}" stroke-width="2"/>'
        )

    def tag(self, x, y, number, color=INK):
        self.circle(x, y, 14, color)
        self.text(x, y + 6, number, 17, PAPER, bold=True)

    def node(self, x, y, w, h, name, detail="", fill=PAPER, color=INK):
        self.rect(x, y, w, h, fill, color)
        mid = x + w / 2
        self.text(
            mid, y + h / 2 + (7 if not detail else -3), name, 21, color, bold=True
        )
        if detail:
            self.text(mid, y + h / 2 + 21, detail, 17, color)

    def letter(self, x, y, color=TEAL, bg=MINT):
        self.rect(x, y, 48, 32, bg, color, 3, 2)
        self.path(f"M{x + 1} {y + 30} l17 -15 m12 0 l17 15", color, 1.5)
        self.path(f"M{x} {y + 2} l24 18 l24 -18", color, 2, fill=bg)

    def rule(self, y):
        self.path(f"M16 {y} H584", RULE, 1.4)


def draw_requests(folder):
    p = Plate(
        281,
        "Two ways into the same laptop",
        "A health check reaches the router. A question from a customer enters Envoy.",
    )
    for i, (who, what, name, op, port, detail, color, tint) in enumerate(
        [
            (
                "Operator",
                "Is it healthy?",
                "Router",
                "GET /health",
                "8080",
                "200 OK",
                TEAL,
                MINT,
            ),
            (
                "Customer",
                "Can I ask?",
                "Envoy",
                "POST a chat",
                "8899",
                "Untested",
                RUST,
                ROSE,
            ),
        ]
    ):
        y = 14 + 139 * i
        p.label(
            16,
            y + 17,
            ["THE CHECK WE RAN", "THE CALL WE STILL OWE THE CUSTOMER"][i],
            color,
        )
        p.node(16, y + 33, 155, 75, who, what)
        p.node(403, y + 33, 181, 75, name, detail, tint, color)
        p.text(287, y + 59, op, 18, color, font=MONO)
        p.arrow(183, y + 70, 391, color, bool(i))
        p.text(286, y + 98, port, 20, color, font=MONO, bold=True)
    p.rule(140)
    p.write(folder, "first-two-doors")

    p = Plate(
        287,
        "One sentence, two paths",
        "The direct check addresses Gemini by name. The second addresses a gateway using auto.",
    )
    p.label(16, 28, "DIRECT REQUEST", TEAL)
    p.node(16, 48, 116, 60, "App")
    p.node(441, 48, 143, 60, "Gemini", "", MINT, TEAL)
    p.text(286, 65, "gemini-2.5-flash-lite", 18, TEAL, font=MONO)
    p.arrow(145, 80, 428, TEAL)
    p.rule(138)
    p.label(16, 169, "ROUTED REQUEST", RUST)
    p.node(16, 188, 116, 75, "App")
    p.node(230, 188, 151, 75, "Gateway", "picks a route", ROSE, RUST)
    p.node(441, 188, 143, 75, "Gemini", "generates", MINT, TEAL)
    p.arrow(144, 226, 218, RUST)
    p.text(181, 212, "auto", 19, RUST, font=MONO)
    p.arrow(392, 226, 430, TEAL)
    p.write(folder, "first-direct")

    p = Plate(
        477,
        "Who opens the connection to Google?",
        "The numbered messages show the order of a routed chat. Dashed segments are replies. Response processing can involve the router again.",
    )
    for x, name in [(48, "App"), (203, "Envoy"), (384, "Router"), (545, "Google")]:
        p.text(x, 31, name, 21, INK, bold=True)
        p.path(f"M{x} 48 V425", RULE, 1.8, "4 6")

    def transfer(n, x1, x2, y, cap, color, back=False):
        direction = 1 if x2 > x1 else -1
        p.arrow(x1 + direction * 3, y, x2 - direction * 4, color, back)
        p.circle(x1, y, 4.5, color)
        if n:
            p.tag(x1, y - 22, n, color)
        p.rect((x1 + x2) / 2 - 54, y - 38, 108, 27, PAPER, "none")
        p.text((x1 + x2) / 2, y - 17, cap, 18, color, bold=True)

    transfer(1, 48, 203, 92, "Chat · 8899", INK)
    transfer(2, 203, 384, 150, "Ask · 50051", RUST)
    transfer(3, 384, 203, 208, "gemini-lab", RUST, True)
    transfer(4, 203, 545, 266, "Request · 443", TEAL)
    transfer(None, 545, 203, 320, "Answer", TEAL, True)
    p.rect(196, 342, 196, 32, GOLD, "none", 4)
    p.text(294, 364, "Check response", 17, INK, bold=True)
    p.path("M203 320 V341 M203 375 V416", INK, 2)
    transfer(5, 203, 48, 416, "Reply", INK, True)
    p.text(300, 461, "Time runs down the page. Dashed arrows carry replies.", 17, SOFT)
    p.write(folder, "first-exchange")

    p = Plate(
        325,
        "Starting a service and using it",
        "The CLI prepares the configuration and invokes Docker. When running, the router has its own health API.",
    )
    p.label(16, 28, "BEFORE THE ROUTER IS LISTENING", RUST)
    p.node(16, 48, 169, 78, "vllm-sr", "local CLI", ROSE, RUST)
    p.arrow(197, 87, 235, RUST)
    p.node(247, 48, 131, 78, "Docker", "runtime")
    p.arrow(390, 87, 428, RUST)
    p.node(440, 48, 144, 78, "Services", "start up")
    p.rule(155)
    p.label(16, 186, "AFTER STARTUP", TEAL)
    for y, l, c, r in [
        (205, "Operator", "health · 8080", "Router"),
        (265, "Chat app", "chat · 8899", "Envoy"),
    ]:
        p.node(16, y, 169, 45, l)
        p.node(440, y, 144, 45, r, "", MINT, TEAL)
        p.arrow(197, y + 31, 428, TEAL)
        p.text(313, y + 19, c, 18, TEAL)
    p.write(folder, "first-startup")

    p = Plate(
        399,
        "Read the destination from the caller's side",
        "Docker maps a port on the Mac to a container listener. Envoy calls a different destination using an automatically selected source port.",
    )
    p.label(16, 27, "A  /  ONE PUBLISHED DESTINATION", TEAL)
    p.rect(16, 47, 260, 98, MINT, TEAL)
    p.text(146, 79, "On the Mac", 21, TEAL, bold=True)
    p.text(146, 117, "127.0.0.1:8899", 21, TEAL, font=MONO)
    p.arrow(288, 96, 312, TEAL)
    p.rect(324, 47, 260, 98, MINT, TEAL)
    p.text(454, 79, "Inside Envoy", 21, TEAL, bold=True)
    p.text(454, 117, "8899/tcp", 21, TEAL, font=MONO)
    p.text(300, 175, "Both numbers describe where a chat is headed.", 19, SOFT)
    p.rule(201)
    p.label(16, 232, "B  /  A NEW CONNECTION INSIDE DOCKER", RUST)
    p.node(16, 255, 185, 84, "Envoy", "temporary port", ROSE, RUST)
    p.node(399, 255, 185, 84, "Router", "listens on 50051", ROSE, RUST)
    p.arrow(213, 283, 387, RUST)
    p.text(300, 272, "Ask", 18, RUST)
    p.arrow(387, 313, 213, RUST, True)
    p.text(300, 338, "Decision", 18, RUST)
    p.text(300, 379, "The reply comes back on the same connection.", 19, SOFT)
    p.write(folder, "first-ports")

    p = Plate(
        334,
        "One request, three names",
        "The client supplied auto. Semantic Router selected gemini-lab. Envoy contacted Google and the response identified Gemini Flash-Lite.",
    )
    p.path("M38 43 V283", RULE, 3)
    for i, (source, value, sub, color) in enumerate(
        [
            ("Client", "auto", "The application delegates the choice.", INK),
            ("Router", "gemini-lab", "The rule names a local destination.", RUST),
            ("Envoy", "Google · 443", "The access log identifies the upstream.", RUST),
            (
                "Response",
                "gemini-2.5-flash-lite",
                "The body reports the provider model.",
                TEAL,
            ),
        ]
    ):
        y = 19 + i * 80
        p.tag(38, y + 19, i + 1, color)
        p.text(68, y + 26, source, 20, color, "start", SANS, True)
        p.text(206, y + 26, value, 21, color, "start", MONO, True)
        p.text(206, y + 52, sub, 17, SOFT, "start")
    p.path("M177 105 h8 V185 h-8", RUST, 2)
    p.write(folder, "first-trace")

    p = Plate(
        485,
        "Every connection in the first stack",
        "The operator and metrics collector reach the router. Envoy sends requests to Google and consults the router. The router can reach Redis on a separate network.",
    )
    p.label(18, 30, "MAC")
    p.label(252, 30, "DOCKER")
    p.rect(235, 46, 349, 300, "#f4f7f4", RULE, 9)
    p.node(17, 68, 144, 57, "Operator")
    p.node(17, 155, 144, 57, "Metrics")
    p.node(17, 260, 144, 64, "Chat app")
    p.node(257, 69, 141, 143, "Router", "policy", ROSE, RUST)
    p.node(454, 109, 114, 64, "Redis", "records", MINT, TEAL)
    p.node(257, 260, 141, 64, "Envoy", "proxy", MINT, TEAL)
    for y, label, c in [(104, "8080", RUST), (191, "9190", RUST), (300, "8899", TEAL)]:
        p.arrow(170, y, 247, c)
        p.text(209, y - 10, label, 19, c, font=MONO, bold=True)
    p.arrow(404, 143, 448, INK)
    p.text(426, 129, "6379", 17, INK, font=MONO)
    p.path("M328 252 V220 m-6 10 l6 -10 l6 10", RUST, 2.5)
    p.text(346, 242, "50051", 19, RUST, "start", MONO, True)
    p.down(327, 331, 393, TEAL)
    p.text(346, 369, "443", 20, TEAL, "start", MONO, True)
    p.label(17, 421, "PROVIDER")
    p.node(235, 401, 349, 66, "Gemini", "generates the answer", MINT, TEAL)
    p.write(folder, "first-map")


def draw_orders(folder):
    p = Plate(
        310,
        "What is missing from the last question?",
        "A customer gives order ORD-42. The assistant says Noted. The next question asks which order it was.",
    )
    p.label(22, 28, "CUSTOMER", TEAL)
    p.rect(22, 39, 495, 79, MINT, "none", 14)
    p.text(41, 71, "My order number is ORD-42.", 24, TEAL, "start", SERIF)
    p.text(41, 101, "Just say “Noted.”", 24, TEAL, "start", SERIF)
    p.path("M25 91 L12 122 L55 115", MINT, 1, fill=MINT)
    p.label(577, 144, "ASSISTANT", RUST, "end")
    p.rect(409, 156, 168, 52, ROSE, "none", 14)
    p.path("M575 180 L588 211 L550 207", ROSE, 1, fill=ROSE)
    p.text(493, 190, "Noted.", 25, RUST, font=SERIF)
    p.label(22, 223, "CUSTOMER", TEAL)
    p.rect(22, 235, 495, 56, MINT, "none", 14)
    p.path("M25 259 L12 295 L55 290", MINT, 1, fill=MINT)
    p.text(41, 270, "Which order number did I mention?", 24, TEAL, "start", SERIF)
    p.write(folder, "order-question")

    p = Plate(
        360,
        "Inside a saved response",
        "The identity is A. The input contains ORD-42 and the output contains Noted. Metadata and expiration describe the saved turn.",
    )
    p.rect(33, 28, 534, 265, GOLD, RULE, 3)
    p.rect(25, 21, 534, 265, PAPER, RULE, 3)
    p.rect(17, 14, 534, 265, PAPER, INK, 3)
    p.label(36, 47, "STORED TURN", TEAL)
    p.text(528, 47, "sr:response:<A>", 18, SOFT, "end", MONO)
    p.path("M18 65 H550", INK, 1.5)
    for i, (label, value) in enumerate(
        [
            ("Input", "My order number is ORD-42."),
            ("Output", "Noted."),
            ("Model", "gemini-2.5-flash-lite"),
            ("Status", "completed"),
            ("Usage", "21 in  +  3 out  =  24 tokens"),
        ]
    ):
        y = 100 + i * 40
        if i == 0:
            p.rect(147, 74, 371, 35, MINT, "none", 4)
        p.text(36, y, label, 19, SOFT, "start", SANS, True)
        p.text(
            157,
            y,
            value,
            20,
            TEAL if i == 0 else INK,
            "start",
            MONO if i == 2 else SANS,
        )
    p.circle(53, 329, 15, PAPER, RUST)
    p.path("M53 320 V329 L61 334", RUST, 2.5)
    p.text(85, 336, "Redis TTL when inspected", 19, SOFT, "start")
    p.text(557, 336, "84,824 seconds", 21, RUST, "end", SANS, True)
    p.write(folder, "order-record")

    p = Plate(
        472,
        "Look up a reply or continue the conversation",
        "The saved response GET ends with a read. A new question with A adds a backend call after history lookup.",
    )
    for index, (title, c, tint, action) in enumerate(
        [
            ("GET  /  Read A", TEAL, MINT, "Return the stored acknowledgment"),
            (
                "POST  /  Ask with A",
                RUST,
                ROSE,
                "Prepare the conversation for a new answer",
            ),
        ]
    ):
        top = 16 + index * 205
        p.label(18, top + 17, title, c)
        p.text(
            580,
            top + 17,
            ["0 backend calls", "1 backend call"][index],
            17,
            c,
            "end",
            SANS,
            True,
        )
        p.node(18, top + 43, 126, 54, "Envoy", "", tint, c)
        p.node(229, top + 43, 142, 54, "Router")
        p.node(456, top + 43, 126, 54, "Redis")
        for x, x2 in [(154, 219), (381, 446)]:
            p.arrow(x, top + 59, x2, c)
            p.arrow(x2, top + 82, x, c, True)
        p.text(300, top + 131, action, 20, c)
        if index == 0:
            p.text(300, top + 167, "“Noted.”", 26, TEAL, font=SERIF)
        else:
            p.node(18, top + 158, 126, 65, "Envoy", "", tint, c)
            p.node(424, top + 158, 158, 65, "Backend")
            p.arrow(155, top + 179, 412, c)
            p.text(284, top + 169, "Three messages", 18, c)
            p.arrow(412, top + 201, 155, c, True)
            p.text(284, top + 229, "“ORD-42”", 22, c, font=SERIF)
    p.rule(206)
    p.write(folder, "order-paths")

    p = Plate(
        476,
        "The second lab, seen from the network",
        "The app reaches Envoy at 9199. Management uses 8380. Envoy and Router talk inside Docker. The backend runs on the Mac.",
    )
    p.rect(234, 14, 351, 448, "#f5f6f1", RULE, 10)
    p.path("M190 53 V444", RULE, 1.5, "5 7")
    p.label(16, 39, "ON THE MAC", TEAL)
    p.label(253, 39, "INSIDE DOCKER", RUST)
    p.node(16, 64, 157, 64, "Operator", "8380", MINT, TEAL)
    p.arrow(185, 96, 247, TEAL)
    p.node(260, 64, 146, 64, "Router", "8080", ROSE, RUST)
    p.arrow(414, 97, 457, RUST)
    p.node(467, 64, 104, 64, "Redis", "6379")
    p.node(16, 239, 157, 64, "Chat app", "9199", MINT, TEAL)
    p.arrow(185, 271, 247, TEAL)
    p.node(260, 239, 146, 64, "Envoy", "8899", ROSE, RUST)
    p.path("M333 226 V141 m-6 10 l6 -10 l6 10", RUST, 2.5)
    p.text(355, 180, "Policy", 19, RUST, "start")
    p.text(355, 205, "50051", 20, RUST, "start", MONO)
    p.node(16, 381, 157, 64, "Handler", "18002", MINT, TEAL)
    p.path("M333 316 V413 H186 m10 -6 l-10 6 l10 6", TEAL, 2.5)
    p.rect(83, 332, 389, 36, PAPER, RULE, 5)
    p.text(277, 356, "host.docker.internal:18002", 18, TEAL, font=MONO)
    p.write(folder, "order-stack")

    p = Plate(
        458,
        "Look inside both envelopes",
        "Request three delivered only the question. Request four delivered the earlier user and assistant messages, followed by the same question.",
    )
    for i, (num, heading, answer, c, tint) in enumerate(
        [
            (3, "Question alone", "UNKNOWN", RUST, ROSE),
            (4, "Question + ID", "ORD-42", TEAL, MINT),
        ]
    ):
        x = 14 + i * 292
        p.tag(x + 19, 32, num, c)
        p.text(x + 45, 39, heading, 20, c, "start", SANS, True)
        p.path(f"M{x + 1} 281 l138 -105 l138 105", c, 1.75, fill=tint)
        if not i:
            p.path("M60 101 H245 M60 152 H245", RULE, 1.5, "5 6")
        else:
            for j, (label, content) in enumerate(
                [("1   CUSTOMER", "My order is ORD-42."), ("2   ASSISTANT", "Noted.")]
            ):
                y = 66 + 74 * j
                p.rect(x + 12, y, 254, 110, PAPER, TEAL, 4)
                p.label(x + 26, y + 25, label, TEAL)
                p.text(x + 26, y + 53, content, 20, INK, "start", SERIF)
        p.rect(x + 12, 214, 254, 105, PAPER, c, 4)
        p.label(x + 26, 239, ("3" if i else "1") + "   CUSTOMER", c)
        p.text(x + 139, 266, "Which order number", 20, INK, font=SERIF)
        p.text(x + 139, 290, "did I mention?", 20, INK, font=SERIF)
        p.path(f"M{x + 1} 281 l67 31 h142 l67 -31 V365 h-276 Z", c, 1.8, fill=tint)
        p.path(f"M{x + 1} 365 l67 -53 m142 0 l67 53", c, 1.5)
        p.text(x + 139, 347, "3 messages" if i else "1 message", 18, c, bold=True)
        p.down(x + 139, 376, 397, c)
        p.text(x + 139, 433, answer, 24, c, font=MONO, bold=True)
    p.write(folder, "order-envelope")

    p = Plate(
        316,
        "A reference can outlive a branch",
        "A was saved. The follow-up used A without saving its own result. Its new ID was absent when read.",
    )
    p.node(20, 23, 214, 85, "First turn A", "store = true", MINT, TEAL)
    p.node(366, 23, 214, 85, "New turn", "store = false", ROSE, RUST)
    p.arrow(246, 72, 354, INK)
    p.text(300, 54, "Use A", 19)
    for i, (label, body, foot, c) in enumerate(
        [
            ("Read A again", "200 · Noted.", "Original is still there", TEAL),
            ("Read new ID", "404 · Missing", "No saved child", RUST),
        ]
    ):
        x = 127 + 346 * i
        p.down(x, 120, 162, c)
        p.text(x, 197, label, 19, c, bold=True)
        p.text(x, 237, body, 25, c, font=SERIF)
        p.text(x, 279, foot, 18, SOFT)
    p.path("M300 136 V286", RULE, 1.5, "5 6")
    p.write(folder, "order-branch")

    p = Plate(
        394,
        "Which address answered at each checkpoint?",
        "Management answers on 8380 initially and after planning. It moves to 8381 and returns to 8380. The first saved ID can still be read.",
    )
    p.label(19, 31, "MANAGEMENT ON THE MAC", TEAL)
    p.text(581, 31, "HTTP 200 at each dot", 17, SOFT, "end")
    for y, port in [(109, 8380), (212, 8381)]:
        p.text(20, y + 7, port, 21, INK, "start", MONO, bold=True)
        p.path(f"M91 {y} H565", RULE, 1.6, "4 6")
    p.path("M129 109 H263 H330 V212 H397 H464 V109 H531", TEAL, 3)
    for x, y, name in [
        (129, 109, "Base"),
        (263, 109, "Plan"),
        (397, 212, "Move"),
        (531, 109, "Restore"),
    ]:
        p.text(x, 74, name, 18, INK, bold=True)
        p.circle(x, y, 9, TEAL, PAPER)
    p.label(19, 267, "CHAT PORT AT EACH CHECKPOINT", RUST)
    for x in [129, 263, 397, 531]:
        p.text(x, 305, "9199", 20, RUST, font=MONO, bold=True)
    p.rule(329)
    p.letter(22, 346)
    p.text(88, 370, "GET the original ID", 20, INK, "start")
    p.arrow(278, 362, 349, TEAL)
    p.text(371, 370, "200 OK · Noted.", 21, TEAL, "start", SANS, True)
    p.write(folder, "order-restart")


def draw_pods(folder):
    p = Plate(
        511,
        "Where does Envoy find the router?",
        "One design puts two Envoy Pods and two router Pods behind separate "
        "Services. Another puts both containers in each of two Pods. "
        "Only the second design lets Envoy reach its router over localhost.",
    )
    p.label(16, 28, "FOUR PODS  /  SCALE EACH ROLE SEPARATELY")
    for x, service, role, fill, color in (
        (16, "Gateway Service", "Envoy", MINT, TEAL),
        (384, "Router Service", "Router", ROSE, RUST),
    ):
        p.rect(x, 48, 200, 168, PAPER, color)
        p.text(x + 100, 78, service, 19, color, bold=True)
        for n, y in enumerate((94, 151), 1):
            p.rect(x + 13, y, 174, 46, fill, color, 5)
            p.text(x + 100, y + 30, f"{role} Pod {n}", 19, color)
    p.text(300, 83, "One call", 17, SOFT)
    p.arrow(207, 117, 379)
    p.text(299, 147, "gRPC", 17, SOFT)
    p.text(299, 171, "50051", 18, INK, font=MONO)
    p.rule(245)
    p.label(16, 278, "TWO PODS  /  SCALE EACH PAIR TOGETHER")
    p.rect(16, 299, 568, 191, PAPER, TEAL)
    p.text(300, 329, "Gateway Service", 19, TEAL, bold=True)
    for n, y in enumerate((344, 415), 1):
        p.rect(30, y, 540, 61, PAPER, RULE)
        p.text(45, y + 37, f"Pod {n}", 17, SOFT, "start", bold=True)
        for x, role, fill, color in (
            (109, "Envoy", MINT, TEAL), (428, "Router", ROSE, RUST)
        ):
            p.rect(x, y + 10, 128, 41, fill, color, 5)
            p.text(x + 64, y + 37, role, 19, color)
        p.arrow(247, y + 40, 417)
        p.text(332, y + 27, "localhost:50051", 17, INK, font=MONO)
    p.write(folder, "first-pods")


def draw_staging(folder):
    filename = Path(__file__).resolve().parents[1] / "lab/inference-results/phase01/live-staging.json"
    stages = json.loads(filename.read_text(encoding="utf-8"))["rows"]
    assert [s["stage"] for s in stages] == ["initial", "parent", "fixed", "fixed", "activated"]
    p = Plate(
        343,
        "Which change can a monitor see?",
        "The fixed CLI saves internal port 8080 on the first apply. "
        "Docker keeps publishing 8471 during both applies. The next serve "
        "activates the change, and health moves to 8470.",
    )
    p.label(16, 29, "SAME ROUTER IMAGE  /  HOST OFFSET +390")
    p.rect(301, 48, 190, 247, GOLD, "none")
    p.label(396, 74, "Restart pending", INK, "middle")
    for y, detail in ((157, "Saved inside"), (234, "Live inside"), (287, "Mac health")):
        p.text(16, y, detail, 17, SOFT, "start")
    for i, (stage, label) in enumerate(zip(
        stages, ("Start", "Parent", "Fix", "Repeat", "Serve")
    )):
        x = 156 + i * 96
        p.text(x, 110, label, 17, INK, bold=True)
        assert stage["pending"] == (i in (2, 3))
        (host,) = [port for port, status in stage["health"].items() if status == 200]
        for y, value in ((150, stage["stored_port"]), (227, int(host) - 390)):
            fill, color = (ROSE, RUST) if value == 8081 else (MINT, TEAL)
            p.rect(x - 38, y - 20, 76, 40, fill, color)
            p.text(x, y + 7, value, 19, color, font=MONO, bold=True)
        p.text(x, 287, host, 18, INK, font=MONO)
    p.rule(303)
    p.text(300, 330, "Only the last step moves the listener.", 18, SOFT)
    p.write(folder, "order-staging")


def draw_opening_figures(folder):
    draw_requests(folder)
    draw_pods(folder)
    draw_orders(folder)
    draw_staging(folder)


if __name__ == "__main__":
    draw_opening_figures(Path(__file__).resolve().parents[1] / "art")
