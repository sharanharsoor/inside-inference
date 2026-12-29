"""Chapter 2 plates. Regenerate from the saved records with Python 3."""

import json
from pathlib import Path

from opening_figures import (
    GOLD,
    INK,
    MINT,
    MONO,
    PAPER,
    ROSE,
    RULE,
    RUST,
    SERIF,
    SOFT,
    TEAL,
    Plate,
)

ROOT = Path(__file__).resolve().parents[1]
NEW = ROOT / "examples/routing"
OLD = ROOT / "lab/inference-results/phase02"


def read(file):
    return json.loads(file.read_text())


def slips(folder):
    p = Plate(
        253,
        "Two questions at the same counter",
        "Two invoices belong at Billing. Number 17 totals 17.40. Number 18 totals 96.10. The last digit determines which record to read.",
    )
    totals = read(OLD / "billsemantic17.json")["ledger"]
    for i, (question, amount) in enumerate(totals.items()):
        x = 21 + i * 290
        p.rect(x, 18, 266, 177, PAPER, INK, r=2)
        p.rect(x + 1, 19, 264, 38, MINT, "none", 0)
        p.letter(x + 13, 27, TEAL, PAPER)
        p.label(x + 78, 44, "TO   /   BILLING", TEAL)
        p.text(x + 21, 100, "Invoice", 28, INK, "start", SERIF)
        p.rect(x + 217, 65, 28, 43, ROSE, "none", 3)
        p.text(x + 217, 99, question[-3], 35, INK, "end", MONO)
        p.text(x + 231, 99, question[-2], 35, RUST, font=MONO, bold=True)
        p.path(f"M{x + 15} 118 h236", RULE, 1.5, "4 5")
        p.label(x + 21, 162, "TOTAL")
        p.text(x + 245, 165, amount, 33, INK, "end", MONO)
    p.text(300, 233, "Would you send the same reply to both?", 24, INK, font=SERIF)
    p.write(folder, "billing-slips")


def route(folder):
    p = Plate(
        330,
        "From the word invoice to port 18001",
        "The keyword gives the billing-marker signal, which triggers billing-route. "
        "That rule offers fixture-a. Its provider points to port 18001 on the host.",
    )
    p.letter(28, 24)
    p.text(98, 50, "Please explain this invoice.", 26, INK, "start", SERIF)
    p.path("M28 73 H570", RULE, 1.5)
    for i, (question, answer) in enumerate(
        [
            ("Which signal fired?", "billing-marker"),
            ("Which decision won?", "billing-route"),
            ("Which model alias?", "fixture-a"),
            ("Which destination?", "Host port 18001"),
        ]
    ):
        y = 114 + 61 * i
        if i:
            p.down(434, y - 39, y - 24, TEAL)
        p.tag(44, y, str(i + 1), TEAL)
        p.text(71, y + 6, question, 19, INK, "start")
        p.rect(297, y - 22, 275, 43, MINT if i < 3 else GOLD, "none")
        p.text(434, y + 7, answer, 21, TEAL if i < 3 else INK, font=MONO)
    p.write(folder, "billing-route")


def paths(folder):
    p = Plate(
        420,
        "Two decisions on the way to the ledger",
        "Envoy asks Semantic Router for a route. On a miss, Envoy calls A and the reply can be stored. A hit supplies the stored answer without visiting A.",
    )
    p.label(26, 31, "ONE REQUEST")
    p.node(25, 51, 154, 70, "Envoy", "port 9199")
    p.arrow(180, 86, 254)
    p.text(217, 74, "gRPC", 17)
    p.node(255, 51, 318, 70, "Semantic Router", "‘invoice’ selects billing", MINT, TEAL)
    p.down(414, 121, 154, TEAL)
    p.node(
        255,
        155,
        318,
        65,
        "May we reuse a reply?",
        "Apply the billing cache policy",
        GOLD,
    )
    p.path("M414 221 V241 H149 V259 M414 241 H451 V259")
    for x, case, color, fill, first, second in [
        (149, "MISS", TEAL, MINT, "Envoy calls A", "Read the ledger"),
        (451, "HIT", RUST, ROSE, "Router replies", "Skip the ledger"),
    ]:
        p.down(x, 259, 285, color)
        p.label(x + 14, 277, case, color)
        p.node(x - 125, 286, 250, 68, first, second, fill, color)
        p.down(x, 355, 382, color)
        p.text(x, 404, "Envoy returns the total", 18, INK)
    p.write(folder, "billing-paths")


def receipts(folder):
    p = Plate(
        378,
        "The price follows the first question",
        "Two independent runs. Starting with 17 makes each reply 17.40. Starting with 18 makes each 96.10. The two middle totals in each run are wrong.",
    )
    for i, first in enumerate([17, 18]):
        rows = read(OLD / f"billsemantic{first}.json")["rows"]
        y = 30 + i * 162
        p.label(23, y, f"FRESH CACHE   /   ASK ABOUT {first} FIRST")
        for j, r in enumerate(rows):
            x = 23 + j * 142
            color = TEAL if r["correct"] else RUST
            fill = MINT if r["correct"] else ROSE
            p.rect(x, y + 14, 127, 109, fill, color, 3)
            p.text(x + 63, y + 41, f"Invoice {r['invoice']}", 18, INK)
            p.text(x + 63, y + 77, r["actual"], 26, color, font=MONO, bold=True)
            p.text(x + 63, y + 109, "Ledger" if r["calls"] else "Cached", 17, INK)
            if not r["correct"]:
                p.path(f"M{x + 24} {y + 69} h79", RUST, 2.5)
    p.text(300, 356, "A crossed-out total disagrees with the ledger.", 19, SOFT)
    p.write(folder, "billing-reversal")


def scores(folder):
    p = Plate(
        315,
        "Which change looked bigger?",
        "On a scale from 0.80 to 1.00, the paraphrase scored about 0.857, punctuation 0.968 and changing the invoice number 0.989. A cutoff of 0.90 accepts the last two.",
    )
    p.label(25, 31, "CLOSER IN THE EMBEDDING SPACE")
    p.arrow(351, 25, 561, SOFT)

    def pos(v):
        return round(44 + 512 * (v - 0.80) / 0.20)

    p.rect(pos(0.9), 56, 256, 200, MINT, "none", 0)
    p.path("M300 51 V256", TEAL, 2, "5 4")
    values = [
        r["similarity"]
        for r in map(
            json.loads, (OLD / "relaxed-events.jsonl").read_text().splitlines()
        )
        if "similarity" in r
    ]
    for i, (name, match, color) in enumerate(
        [
            ("New wording", 0.85738635, INK),
            ("Punctuation", 0.9680809, TEAL),
            ("Different invoice", 0.9888768, RUST),
        ]
    ):
        v = next(n for n in values if abs(n - match) < 0.000001)
        y = 101 + 65 * i
        p.text(44, y - 16, name, 19, color, "start", bold=True)
        p.path(f"M44 {y} H556", RULE, 1.5)
        p.path(f"M44 {y} H{pos(v)}", color, 3)
        p.circle(pos(v), y, 7, color)
        p.text(
            pos(v) + (56 if i == 0 else -29),
            y - 13,
            f"{v:.3f}",
            18,
            color,
            font=MONO,
        )
    p.path("M44 257 H556", INK, 2)
    for val in [0.80, 0.85, 0.90, 0.95, 1]:
        x = pos(val)
        p.path(f"M{x} 257 v7")
        p.text(x, 286, f"{val:.2f}", 17, INK, font=MONO, bold=val == 0.90)
    p.label(300, 308, "CUTOFF", TEAL, "middle")
    p.write(folder, "billing-scores")


def correction(folder):
    p = Plate(
        312,
        "Same question, new fact",
        "The ledger changes to 93.10. Exact matching serves the old 96.10. Disabling reuse on billing reads the new total.",
    )
    p.label(18, 32, "INVOICE 18")
    for j, label in enumerate(["First ask", "Repeat", "After edit"]):
        p.text(218 + j * 146, 66, label, 18, INK, bold=True)
    p.path("M437 46 V293", RUST, 1.6, "4 5")
    p.text(414, 26, "Ledger corrected", 17, RUST, bold=True)
    for i, (label, mode) in enumerate(
        [("Ledger", "off"), ("Exact", "exact"), ("Selective", "selective")]
    ):
        y = 83 + i * 75
        p.text(19, y + 32, label, 20, INK, "start", bold=True)
        rows = read(NEW / f"update-{mode}.json")["rows"][1:4]
        for j, r in enumerate(rows):
            x = 218 + j * 146
            fill, color = (MINT, TEAL) if r["correct"] else (ROSE, RUST)
            if i == 0:
                fill, color = GOLD, INK
            p.rect(x - 61, y, 122, 62, fill, "none")
            p.text(x, y + (39 if i == 0 else 26), r["actual"], 23, color, font=MONO)
            if i:
                p.text(
                    x,
                    y + 50,
                    "Reuse" if r["source"] == "cache" else "Ask again",
                    16,
                    color,
                    bold=True,
                )
    p.write(folder, "billing-correction")


def subjects(folder):
    p = Plate(
        423,
        "The same destination for two different reasons",
        "Computer science routes to A. The derivative has a math route. The emperor question falls through. Both of the latter go to B.",
    )
    data = read(NEW / "math.json")["rows"]
    p.node(74, 17, 452, 66, "Vela Domain", "Evidence about the subject", MINT, TEAL)
    p.down(300, 83, 112)
    p.node(74, 113, 452, 58, "Which configured rule wins?", fill=GOLD)
    p.path("M300 171 V191 H104 M300 191 H496")
    for i, (prompt, name) in enumerate(
        [
            ("Hash table", "CS rule"),
            ("Derivative", "Math rule"),
            ("Emperor", "Fallback"),
        ]
    ):
        x = 104 + i * 196
        p.down(x, 191, 217)
        p.node(x - 88, 218, 176, 66, name, prompt)
        p.text(
            x, 311, data[i]["headers"]["x-vsr-selected-confidence"], 18, SOFT, font=MONO
        )
        p.path(f"M{x} 319 V333")
    p.down(104, 333, 353)
    p.path("M300 333 H496")
    p.down(398, 333, 353)
    p.node(16, 354, 176, 54, "Fixture A", fill=MINT, color=TEAL)
    p.node(213, 354, 371, 54, "Fixture B", fill=MINT, color=TEAL)
    p.write(folder, "billing-subjects")


def tutors(folder):
    p = Plate(
        337,
        "Could switching tutors have helped?",
        "Two automatic replies passed the exact check. One more could have passed by switching tutors. Both tutors failed on five prompts.",
    )
    data = read(NEW / "tutors.json")["rows"]
    p.label(24, 30, "EIGHT QUESTIONS   /   ONE SQUARE PER QUESTION")
    for i, name in enumerate(["auto", "Qwen", "SmolLM2", "Either"]):
        y = 57 + i * 61
        p.text(23, y + 29, "Gateway" if i == 0 else name, 20, INK, "start", bold=True)
        total = 0
        for j, row in enumerate(data):
            x = 144 + 49 * j
            passed = any(
                row[who]["answer"].strip() == row["expected"]
                for who in (("Qwen", "SmolLM2") if name == "Either" else (name,))
            )
            total += passed
            p.rect(x, y, 40, 41, MINT if passed else PAPER, TEAL if passed else RULE, 4)
            if passed:
                p.path(f"M{x + 10} {y + 21} l7 7 l14 -16", TEAL, 3)
            else:
                p.path(f"M{x + 14} {y + 21} h12", SOFT, 2)
        p.text(563, y + 29, f"{total}/8", 19, INK, font=MONO)
    p.rect(237, 51, 50, 237, "none", RUST, 7, 2)
    p.path("M262 288 V310 H285", RUST, 2)
    p.text(297, 316, "65 minus 27", 19, RUST, "start", bold=True)
    p.write(folder, "billing-tutors")


def draw_routing_figures(folder):
    for draw in (slips, route, paths, receipts, scores, correction, subjects, tutors):
        draw(folder)


if __name__ == "__main__":
    draw_routing_figures(ROOT / "art")
