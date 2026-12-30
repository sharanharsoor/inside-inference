"""Chapter 3. All positions are one-based except explicit tensor indices."""

import json
from pathlib import Path
from statistics import median

from opening_figures import (
    GOLD,
    INK,
    MINT,
    MONO,
    PAPER,
    ROSE,
    RULE,
    RUST,
    SOFT,
    TEAL,
    Plate,
)

DATA = Path("lab/inference-results/phase03")


def prompt():
    p = Plate(
        368,
        "Seven words take 38 places",
        "The user sentence fills positions 25 to 32. The assistant cue ends with token 198.",
    )
    p.label(24, 33, "WHAT THE CHAT TEMPLATE ADDS")
    for i, (span, label, count) in enumerate(
        [
            ("1 to 21", "System turn", 21),
            ("22 to 24", "User header", 3),
            ("25 to 32", "Our question", 8),
            ("33 to 34", "End marker and newline", 2),
            ("35 to 38", "Start of the assistant turn", 4),
        ]
    ):
        y = 52 + i * 42
        p.rect(22, y, 556, 36, MINT if i == 2 else ROSE if i == 4 else PAPER, RULE)
        p.text(37, y + 24, span, 17, SOFT, "start", MONO)
        p.text(165, y + 24, label, 19, INK, "start", bold=i == 2)
        p.text(556, y + 24, count, 18, TEAL if i == 2 else INK, "end", MONO, True)
    p.down(490, 258, 279, RUST)
    for x, w, label in [
        (24, 211, "<|im_start|>"),
        (245, 76, "ass"),
        (331, 109, "istant"),
        (450, 127, "newline"),
    ]:
        p.rect(x, 283, w, 42, ROSE if x == 450 else PAPER, RUST)
        p.text(x + w / 2, 310, label, 18, RUST, font=MONO)
    p.text(514, 349, "ID 198", 17, RUST, font=MONO)
    p.text(28, 349, "The last four pieces, enlarged", 17, SOFT, "start")
    return p


def logits():
    p = Plate(
        371,
        "The last row",
        "The scores at the final newline predict the first token of the answer. The five most likely tokens account for about 95 percent.",
    )
    p.label(24, 34, "END OF THE PROMPT")
    for i, (x, w, t) in enumerate(
        [(24, 150, "…"), (184, 82, "ass"), (276, 112, "istant"), (398, 176, "newline")]
    ):
        p.rect(x, 54, w, 43, MINT if i == 3 else PAPER, TEAL if i == 3 else RULE)
        p.text(x + w / 2, 82, t, 19, TEAL if i == 3 else SOFT, font=MONO)
    p.down(486, 97, 128, TEAL)
    p.text(25, 150, "Position 38", 20, TEAL, "start", bold=True)
    p.text(575, 150, "49,152 scores become probabilities", 18, INK, "end")
    records = json.loads((DATA / "first-forward.json").read_text())["top_next_tokens"]
    for j, rec in enumerate(records):
        y = 174 + j * 37
        p.text(25, y + 17, rec["text"], 19, INK, "start", MONO)
        p.rect(
            112,
            y,
            365 * rec["probability"] / 0.6,
            20,
            TEAL if j == 0 else "#9fc8bc",
            "none",
            3,
        )
        p.text(573, y + 17, f"{rec['probability']:.2%}", 18, INK, "end", MONO)
    return p


def ledger():
    p = Plate(
        346,
        "Two ways to choose hash",
        "Call two has 39 positions available either way. In the second run only A needs a new set of keys and values.",
    )
    p.label(25, 32, "CALL 2    /    WE JUST CHOSE A")
    for i, (label, fill, detail) in enumerate(
        [
            ("Start over", ROSE, "39 fresh inputs"),
            ("Keep the previous work", MINT, "1 fresh input"),
        ]
    ):
        y = 71 + 128 * i
        p.text(26, y, label, 20, INK, "start", bold=True)
        p.text(574, y, detail, 18, SOFT, "end")
        p.rect(25, y + 15, 335, 58, fill, RUST if i == 0 else TEAL)
        p.text(
            192,
            y + 51,
            ["Read all 38 again", "Reuse 38 sets of K and V"][i],
            19,
            RUST if i == 0 else TEAL,
        )
        p.rect(368, y + 15, 52, 58, ROSE, RUST)
        p.text(394, y + 51, "A", 22, RUST, font=MONO)
        p.arrow(430, y + 44, 466)
        p.text(572, y + 51, "' hash'", 21, INK, "end", MONO)
    p.path("M25 294H575", RULE)
    p.text(300, 325, "Both choose the same next token, ID 15345.", 19, INK)
    return p


def causal():
    p = Plate(
        360,
        "Who can look at whom?",
        "Each new query has access to its own position and everything to its left. Gray marks positions hidden by the causal mask.",
    )
    p.label(24, 32, "WHICH POSITIONS CAN THIS QUERY READ?")
    for i, t in enumerate(["prompt", "A", "hash", "table"]):
        x = 160 + i * 106
        p.text(x + 50, 76, t, 19, SOFT, font=MONO)
        p.text(
            141,
            115 + i * 52,
            ["newline", "A", "hash", "table"][i],
            18,
            INK,
            "end",
            MONO,
        )
        for j in range(4):
            y = 86 + 52 * j
            p.rect(x, y, 100, 46, MINT if j >= i else "#eeede8", "none", 4)
            p.text(
                x + 50,
                y + 29,
                ("38 keys" if i == 0 else "read") if j >= i else "hidden",
                17,
                TEAL if j >= i else SOFT,
                bold=j == i,
            )
    p.text(300, 319, "The last prompt position can see all 38 prompt keys.", 18, INK)
    p.text(300, 343, "It cannot see the answer it is about to start.", 18, INK)
    return p


def heads():
    p = Plate(
        336,
        "Nine queries, three shared pairs",
        "In each row three independent query heads consult the same set of keys and values. Each produces its own 64 numbers.",
    )
    p.label(28, 36, "QUERY HEADS")
    p.label(359, 36, "KEY AND VALUE HEADS")
    for row in range(3):
        y = 55 + 73 * row
        for j in range(3):
            x = 28 + 87 * j
            p.rect(x, y, 78, 53, PAPER, TEAL)
            p.text(x + 39, y + 34, "Q" + str(3 * row + j), 21, TEAL, font=MONO)
        p.arrow(293, y + 27, 341)
        p.rect(357, y, 214, 53, [MINT, GOLD, ROSE][row], RULE)
        p.text(464, y + 34, f"K{row}   and   V{row}", 21, INK, font=MONO)
    p.text(300, 290, "Nine different mixtures go forward.", 20, INK, bold=True)
    p.text(
        300,
        318,
        "Only three K vectors and three V vectors stay per position.",
        17,
        SOFT,
    )
    return p


def pending():
    p = Plate(
        354,
        "The handoff at call twelve",
        "When token fifty is chosen, the KV tensors cover 49 positions. At the next call it joins the cache and token 51 waits outside.",
    )
    for i, num in enumerate([12, 13]):
        y = 37 + 142 * i
        p.text(26, y, f"After call {num}", 21, INK, "start", bold=True)
        p.text(574, y, f"Text length {50 + i}", 18, SOFT, "end", MONO)
        p.rect(26, y + 17, 346, 69, MINT, TEAL)
        p.text(199, y + 45, f"Positions 1 to {49 + i}", 19, TEAL, bold=True)
        p.text(199, y + 70, "ends in " + ["' or'", "' hash'"][i], 18, TEAL, font=MONO)
        p.rect(391, y + 17, 183, 69, ROSE, RUST)
        p.text(482, y + 45, f"Position {50 + i}", 19, RUST, bold=True)
        p.text(482, y + 70, ["' hash'", "' table'"][i], 18, RUST, font=MONO)
    p.path("M482 124 C482 168 291 139 291 191 m-7 -10 l7 10 l7 -10", RUST, 2.3)
    p.label(200, 297, "ALREADY CACHED", TEAL, "middle")
    p.label(482, 297, "JUST CHOSEN", RUST, "middle")
    p.text(300, 334, "The last choice becomes the next input.", 20, INK)
    return p


def fork():
    p = Plate(
        348,
        "The question mark changes",
        "The chats agree through the first digit. Their next digits differ. A later identical question mark receives a different context.",
    )
    p.label(27, 35, "33 SHARED POSITIONS")
    p.label(359, 35, "8 TO RECOMPUTE", RUST)
    p.rect(25, 99, 230, 73, MINT, TEAL)
    p.text(140, 129, "… invoice number", 19, TEAL, font=MONO)
    p.text(140, 155, "space, then 1", 17, TEAL)
    for i, digit in enumerate(["7", "8"]):
        y = 58 + 98 * i
        p.path(f"M255 135 Q280 135 280 {y + 29}H301", INK, 2)
        for x, w, token, fill in [
            (301, 61, digit, ROSE),
            (372, 62, "?", GOLD),
            (444, 130, "6 more", PAPER),
        ]:
            p.rect(x, y, w, 58, fill, RUST if x == 301 else RULE)
            p.text(x + w / 2, y + 36, token, 20, INK, font=MONO)
    p.down(403, 215, 247)
    p.text(27, 273, "Same token, same position", 22, INK, "start", bold=True)
    p.text(
        27,
        302,
        "Layer 0    The question mark has identical K and V.",
        18,
        SOFT,
        "start",
    )
    p.text(
        27,
        329,
        "Layer 1    Both now depend on which digit came before.",
        18,
        INK,
        "start",
    )
    return p


def clocks():
    p = Plate(
        391,
        "Two clocks for the same answer",
        "Dots mark medians for first and final token readiness. Whiskers span three CPU runs. The final 24 tokens cost more time than adding 192 prompt positions.",
    )
    p.label(24, 36, "INPUT / OUTPUT")
    p.circle(238, 30, 6, TEAL)
    p.text(252, 36, "First ready", 18, TEAL, "start")
    p.circle(409, 30, 6, RUST)
    p.text(423, 36, "Finished", 18, RUST, "start")
    data = json.loads((DATA / "prefill-decode-timing.json").read_text())["summaries"]

    def scale(v):
        return 137 + v * 0.80

    for n in range(0, 501, 100):
        x = scale(n)
        p.path(f"M{x} 63V303", RULE, 1)
        p.text(x, 329, n, 16, SOFT, font=MONO)
    for i, r in enumerate(data):
        y = 92 + i * 60
        x1, x2 = [
            scale(r[k]["median"]) for k in ["first_token_ready_ms", "total_local_ms"]
        ]
        p.text(
            116,
            y + 6,
            f"{r['prompt_tokens']} / {r['output_tokens']}",
            17,
            INK,
            "end",
            MONO,
        )
        p.path(f"M{x1} {y}H{x2}", "#b9b6aa", 4)
        for k, color in [("first_token_ready_ms", TEAL), ("total_local_ms", RUST)]:
            a, b, m = [scale(r[k][f]) for f in ["min", "max", "median"]]
            p.path(f"M{a} {y - 9}v18 M{a} {y}H{b} M{b} {y - 9}v18", color, 1.6)
            p.circle(m, y, 6, color)
    p.text(335, 369, "Milliseconds since the prompt went in", 18, SOFT)
    return p


def edges():
    p = Plate(
        377,
        "Do later calls get faster?",
        "The middle of three CPU measurements at each of 31 decode steps. The two curves fluctuate with no sustained fall. Shading marks the two five-call windows.",
    )
    rows = json.loads((DATA / "prefill-decode-timing.json").read_text())["trials"]
    p.label(25, 33, "DECODE  /  MILLISECONDS")
    for x, length, color in ((298, 64, TEAL), (440, 256, RUST)):
        p.circle(x, 27, 6, color)
        p.text(x + 14, 33, f"{length} tokens", 18, color, "start", MONO)

    def x(i):
        return 83 + i * 15.6

    def y(ms):
        return 294 - (ms - 9) * 32

    for i, label in ((0, "First 5"), (26, "Last 5")):
        p.rect(x(i) - 8, 80, 78, 215, "#efede6", "none", 2)
        p.text(x(i + 2), 70, label, 17, SOFT)
    for ms in range(9, 16):
        p.path(f"M66 {y(ms)}H571", RULE, 1)
        p.text(53, y(ms) + 6, ms, 16, SOFT, "end", MONO)
    for i in (0, 4, 9, 14, 19, 24, 26, 30):
        p.text(x(i), 321, i + 1, 16, SOFT, font=MONO)
    for n, color in ((256, RUST), (64, TEAL)):
        times = [
            r["decode_forward_ms"]
            for r in rows
            if r["prompt_tokens"] == n and r["output_tokens"] == 32
        ]
        points = [(x(i), y(median(t))) for i, t in enumerate(zip(*times))]
        p.path("M" + " L".join(f"{a:.2f} {b:.2f}" for a, b in points), color, 2)
        for a, b in points:
            p.circle(round(a, 2), round(b, 2), 3, color)
    p.text(312, 358, "Decode call after prefill", 18, SOFT)
    return p


def draw_token_figures(folder):
    for fn in (prompt, logits, ledger, causal, heads, pending, fork, clocks, edges):
        fn().write(folder, "token-" + fn.__name__)


if __name__ == "__main__":
    draw_token_figures(Path("art"))
