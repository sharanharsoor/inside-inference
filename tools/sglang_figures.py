"""Chapter 6. Draw the tree, the serving traces and the answers readers saw."""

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
    SOFT,
    TEAL,
    Plate,
)

DATA = Path("lab/inference-results/phase06")
CUTS = Path("examples/sglang/cuts.json")


def band(p, y, parts, *, x=32, w=536, h=46):
    total = sum(n for n, *_ in parts)
    for n, name, fill, color in parts:
        width = w * n / total
        p.rect(x, y, width, h, fill, color, r=0)
        if name:
            p.text(x + width / 2, y + h / 2 + 6, name, 18, color, bold=True)
        x += width


def opening(out):
    p = Plate(
        303,
        "One report, two investigations",
        "The same text leads to a question about the network or a question about the worker.",
    )
    p.label(32, 32, "A QUEUE STOPS DRAINING")
    p.path(
        "M245 154 H282 Q301 154 301 135 V100 Q301 83 318 83 H334 M282 154 Q301 154 301 173 V207 Q301 224 318 224 H334",
        TEAL,
        3,
    )
    p.circle(283, 154, 5, TEAL)
    p.rect(33, 88, 218, 132, MINT, TEAL)
    p.label(49, 116, "Shared report", TEAL)
    for i, w in enumerate((176, 148, 172, 96)):
        p.path(f"M51 {137 + i * 19} h{w}", TEAL, 5 if i == 0 else 3)
    for y, label, first, second in [
        (38, "Network", "Could the connection", "be timing out?"),
        (179, "Worker", "Is the retry policy", "causing a loop?"),
    ]:
        p.rect(333, y, 235, 93, PAPER, INK)
        p.label(349, y + 25, label)
        p.text(349, y + 52, first, 18, INK, "start")
        p.text(349, y + 75, second, 18, INK, "start")
    p.write(out, "sg-report")

    p = Plate(
        326,
        "A lookup leaves a divider",
        "A path of five is split after token 30. Its slot numbers stay 101 through 105.",
    )
    p.label(34, 35, "BEFORE LOOKUP")
    p.label(34, 204, "AFTER LOOKUP")
    for y in (55, 219):
        p.text(33, y + 27, "Token ID", 17, SOFT, "start")
        p.text(33, y + 63, "Slot ID", 17, SOFT, "start")
        for i in range(5):
            gap = 16 if y == 219 and i >= 3 else 0
            x = 141 + i * 82 + gap
            if i == 0 or (y == 219 and i == 3):
                w = 410 if y == 55 else 246 if i == 0 else 164
                p.rect(
                    x,
                    y,
                    w,
                    80,
                    MINT if y == 219 and i == 0 else PAPER,
                    TEAL if y == 219 else SOFT,
                )
            else:
                p.path(f"M{x} {y + 11} v58", RULE, 1)
            p.text(x + 41, y + 28, (i + 1) * 10, 22, INK, font=MONO, bold=True)
            p.text(x + 41, y + 63, 101 + i, 20, TEAL, font=MONO)
    p.text(36, 167, "B starts with 10, 20, 30. Then it asks for 60.", 19, RUST, "start")
    p.down(395, 176, 214, RUST)
    p.write(out, "sg-split")

    p = Plate(
        302,
        "The protected path",
        "A protects the three shared slots and two of its own. Only slots 106 and 107 can be evicted.",
    )
    p.label(32, 34, "A IS STILL READING")
    p.path(
        "M46 150 H92 M277 150 H294 Q315 150 315 128 V98 Q315 81 332 81 H361", TEAL, 4
    )
    p.path("M294 150 Q315 150 315 172 V202 Q315 219 332 219 H361", RUST, 3, "5 5")
    p.circle(46, 150, 9, INK)
    p.text(46, 186, "Root", 16, SOFT)
    for x, y, w, title, slots, fill, color in [
        (90, 103, 188, "Shared", "101 102 103", MINT, TEAL),
        (360, 34, 208, "A  ·  held", "104 105", MINT, TEAL),
        (360, 172, 208, "B  ·  available", "106 107", ROSE, RUST),
    ]:
        p.rect(x, y, w, 94, fill, color)
        p.text(x + w / 2, y + 34, title, 19, color, bold=True)
        p.text(x + w / 2, y + 68, slots, 21, INK, font=MONO)
    p.text(32, 270, "7 indexed   /   5 protected", 19, TEAL, "start", bold=True)
    p.write(out, "sg-pin")


def service(out):
    p = Plate(
        412,
        "Inside the local SGLang service",
        "HTTP enters at port 18017. The scheduler asks for a matching path, then sends work to the model. Detokenization returns text to the front end.",
    )
    p.label(30, 33, "ONLINE RUN   /   PORT 18017")
    p.node(30, 57, 158, 68, "Client", "text or IDs")
    p.arrow(189, 92, 244)
    p.node(
        246, 57, 324, 68, "HTTP + tokenizer manager", "dispatch and return", MINT, TEAL
    )
    p.down(481, 126, 185)
    p.text(472, 161, "request", 17, SOFT, "end")
    p.node(348, 187, 222, 65, "Scheduler", "which work next?")
    p.node(30, 187, 219, 65, "Prefix index", "which slots?", GOLD)
    p.arrow(346, 208, 251)
    p.arrow(251, 230, 346, TEAL)
    p.down(459, 253, 309)
    p.node(348, 310, 222, 72, "Model runner", "weights + KV pool", GOLD)
    p.node(30, 310, 219, 72, "Detokenizer", "IDs to text", MINT, TEAL)
    p.arrow(346, 349, 251, TEAL)
    p.text(298, 338, "IDs", 16, TEAL)
    p.path("M301 242 V185", PAPER, 10)
    p.path("M140 309 V281 H282 Q301 281 301 262 V126 m-6 11 l6 -11 l6 11", TEAL, 2.5)
    p.text(212, 274, "text", 17, TEAL)
    p.arrow(245, 109, 190, TEAL)
    p.write(out, "sg-service")


def pressure(out):
    evidence = json.loads((DATA / "pressure/pressure-summary.json").read_text())[
        "results"
    ]["256"]["events"]
    a, c = evidence[2:4]
    p = Plate(
        325,
        "How can 64 be both the start and the finish?",
        "A and B occupy 96 positions each. C needs 96. Returning B as one piece restores the starting free count after C.",
    )
    p.label(32, 34, "BEFORE C   /   256 POSITIONS")
    band(
        p,
        52,
        [
            (96, "A   96", MINT, TEAL),
            (96, "B   96", ROSE, RUST),
            (c["free_at_pick"], "64 free", PAPER, SOFT),
        ],
    )
    p.path("M367 112 v10 h67 v-10 M434 122 H568 V112", INK)
    p.text(399, 148, "32 short", 17, RUST, bold=True)
    p.text(502, 148, "64 free", 17, SOFT)
    p.text(32, 147, "C needs 96", 21, INK, "start", bold=True)
    p.label(32, 202, "AFTER C   /   B HAS LEFT")
    band(
        p,
        220,
        [
            (96, "A   96", MINT, TEAL),
            (c["fresh"], "C   96", GOLD, INK),
            (64, "64 free", PAPER, SOFT),
        ],
    )
    p.text(300, 302, "64 free + 96 returned − 96 allocated = 64 free", 19, INK)
    p.write(out, "sg-shortfall")
    p = Plate(
        309,
        "The 97 available positions",
        "A protects its first 95 only. The final slot is outside this range. B's 96 make 97 eligible.",
    )
    p.label(32, 35, "THE THIRD REQUEST   /   A RETURNS")
    p.text(32, 78, "95 protected", 19, TEAL, "start", bold=True)
    p.text(310, 78, "96 eligible", 19, RUST, bold=True)
    band(
        p,
        93,
        [
            (a["derived_protected"], "A through 95", MINT, TEAL),
            (1, "", ROSE, RUST),
            (96, "B", ROSE, RUST),
            (64, "64 free", PAPER, SOFT),
        ],
        h=63,
    )
    p.path("M232 91 v68", RUST, 3)
    p.path("M232 162 V181 H151 V195", RUST, 2)
    p.text(151, 219, "A’s last slot", 18, RUST, bold=True)
    p.text(333, 220, "1 + 96 = 97 eligible", 18, RUST, "start", bold=True)
    p.path("M32 244 H568", RULE)
    p.text(300, 281, "256 − 64 free − 97 eligible = 95 protected", 20, INK)
    p.write(out, "sg-ninety-seven")


def cuts(out):
    report = json.loads(CUTS.read_text())
    cases = {r["length"]: r["calls"] for r in report["trials"]}
    p = Plate(
        309,
        "A divider in B",
        "The same 96 positions can be reclaimed as one long leaf or as a shorter ending. The earlier visit changes where that ending begins.",
    )
    for y, n in [(37, 0), (176, 64)]:
        req, back = cases[n][-2:]
        p.label(
            32,
            y,
            "B   /   NO EXTRA VISIT" if not n else "B   /   RETURN TO THE FIRST 64",
        )
        count = sum(req["leaves"])
        loss = (count, f"Release {count}", ROSE, RUST)
        parts = (
            [(back["hit"], f"Keep {back['hit']}", MINT, TEAL), loss] if n else [loss]
        )
        band(p, y + 17, parts)
        p.text(
            32,
            y + 96,
            f"B returns  ·  {back['hit']} reused, {back['fresh']} fresh",
            19,
            INK,
            "start",
        )
    p.path("M32 154 H568", RULE)
    p.write(out, "sg-divider")
    p = Plate(
        418,
        "One step from 65 to 66",
        "At 65 the segments released in order are 31 and 1. At 66 the first two segments release 30 and 1. A further 65 must go.",
    )
    p.label(32, 35, "RELEASE FROM THE END   /   TARGET 32")
    for n, y in [(65, 76), (66, 245)]:
        c, back = cases[n][-2:]
        leaves = c["leaves"]
        p.text(32, y, f"Earlier visit to {n}", 20, INK, "start", bold=True)
        p.text(
            568,
            y,
            f"{back['hit']} survive",
            20,
            TEAL if back["hit"] else RUST,
            "end",
            bold=True,
        )
        for i, (x, w, v) in enumerate(
            [(32, 257, n - 1), (299, 62, 1), (371, 197, 96 - n)]
        ):
            taken = i > 0 or not back["hit"]
            color = RUST if taken else TEAL
            p.rect(x, y + 16, w, 53, ROSE if taken else MINT, color)
            p.text(x + w / 2, y + 49, v, 23, color, bold=True)
        p.arrow(540, y + 85, 403, RUST)
        p.arrow(351, y + 85, 310, RUST)
        if not back["hit"]:
            p.arrow(270, y + 85, 52, RUST)
        p.text(
            32,
            y + 120,
            " + ".join(map(str, leaves)) + f" = {sum(leaves)} released",
            19,
            INK,
            "start",
        )
    p.path("M32 218 H568", RULE)
    p.text(
        32,
        397,
        "Segments shown separately so the single slot is visible.",
        16,
        SOFT,
        "start",
    )
    p.write(out, "sg-cliff")
    rows = report["fork"]["calls"]
    p = Plate(
        330,
        "Who can still reach the report?",
        "Two readers each ask about 128 positions. C removes the right ending and the right reader still gets the first 64.",
    )
    p.label(30, 32, "THE TWO INVESTIGATORS   /   C ARRIVES")
    p.path("M222 149 H268 Q285 149 285 130 V99 Q285 81 304 81 H335", TEAL, 3)
    p.path("M267 149 Q285 149 285 168 V192 Q285 212 304 212 H335", RUST, 3, "5 6")
    p.node(30, 110, 195, 78, "Bug report", f"{rows[1]['hit']} shared", MINT, TEAL)
    p.node(337, 47, 232, 72, "Network", "64 private positions", MINT, TEAL)
    p.node(
        337, 176, 232, 72, "Worker", f"{sum(rows[-2]['leaves'])} released", ROSE, RUST
    )
    p.text(30, 240, "Before C", 17, SOFT, "start", bold=True)
    p.text(30, 267, "64 + 64 + 64 = 192", 20, INK, "start")
    p.text(
        30,
        305,
        f"Worker returns  ·  {rows[-1]['hit']} reused   +   {rows[-1]['fresh']} fresh",
        20,
        TEAL,
        "start",
        bold=True,
    )
    p.write(out, "sg-fork")


def attention(out):
    p = Plate(
        305,
        "Which work has disappeared?",
        "With reuse off the second question needs 512, 512 and 8 positions. With reuse on it needs only the last eight.",
    )
    p.label(32, 34, "SECOND QUESTION   /   1,032 POSITIONS")
    for y, folder, label in [
        (72, "mac3-control", "Reuse off"),
        (184, "mac3-online", "Reuse on"),
    ]:
        base = DATA / folder
        warm = json.loads((base / "prefix-summary.json").read_text())["warm"]
        step = json.loads((base / "scheduler-trace.json").read_text())[2]["chunks"]
        p.text(32, y, label, 20, INK, "start", bold=True)
        p.text(
            568,
            y,
            f"Server TTFT  ·  {warm['server_ttft_ms'] / 1000:.2f} s",
            19,
            INK,
            "end",
        )
        if len(step) == 1:
            band(p, y + 14, [(warm["cached"], "1,024 reused", MINT, TEAL)], w=447)
        else:
            band(
                p,
                y + 14,
                [(c["new"], f"{c['new']} fresh", GOLD, INK) for c in step[:-1]],
                w=447,
            )
        p.rect(487, y + 14, 81, 46, ROSE, RUST, r=0)
        p.text(527, y + 43, "8 fresh", 18, RUST, bold=True)
    p.text(
        32, 281, "The last piece is enlarged here so we can read it.", 17, SOFT, "start"
    )
    p.write(out, "sg-chunks")

    p = Plate(
        298,
        "Two queries and six keys",
        "The first new query belongs at position five. It must be able to see the four previous keys as well as its own.",
    )
    p.label(30, 32, "KEY POSITIONS")
    for x, right in [(58, False), (347, True)]:
        col = TEAL if right else RUST
        p.text(
            x + 112,
            73,
            "Right alignment" if right else "Starts too early",
            20,
            col,
            bold=True,
        )
        for j in range(6):
            p.text(x + j * 37 + 16, 109, j + 1, 17, SOFT)
        for i in range(2):
            y = 121 + i * 39
            p.text(x - 6, y + 22, f"Q{i + 5}", 16, SOFT, "end", bold=True)
            for j in range(6):
                usable = j <= (4 if right else 0) + i
                p.rect(
                    x + j * 37,
                    y,
                    32,
                    32,
                    (MINT if right else ROSE) if usable else PAPER,
                    col if usable else RULE,
                    r=3,
                )
                if usable:
                    p.circle(x + j * 37 + 16, y + 16, 4, col)
        p.text(
            x + 108,
            230,
            "5 then 6 keys" if right else "1 then 2 keys",
            19,
            col,
            bold=True,
        )
    p.text(300, 271, "A dot marks a key this query can read.", 18, SOFT)
    p.write(out, "sg-mask")

    s = json.loads((DATA / "attention-shape.json").read_text())["examples"][1]
    p = Plate(
        316,
        "Inside the native PyTorch extension",
        "Actual queries occupy only the last eight rows of the array given to scaled dot product attention. The rows at the top are discarded.",
    )
    p.label(32, 34, "ROWS PER HEAD   /   SYNTHETIC PROBE")
    p.node(32, 158, 115, 66, "Input Q", f"{s['fresh']} rows", MINT, TEAL)
    p.node(454, 158, 115, 66, "Return", f"{s['returned'][0]} rows", MINT, TEAL)
    p.text(300, 78, f"SDPA accepts {s['sdpa']['query'][2]:,}", 19, INK, bold=True)
    p.rect(187, 95, 226, 70, PAPER, RULE, r=0)
    p.text(300, 122, "1,024 placeholder", 18, SOFT)
    p.text(300, 148, "rows at the top", 18, SOFT)
    p.rect(187, 165, 226, 54, MINT, TEAL, r=0)
    p.text(300, 198, "8 real queries", 20, TEAL, bold=True)
    p.arrow(148, 191, 184, TEAL)
    p.arrow(414, 191, 451, TEAL)
    p.path("M32 250 H568", RULE)
    p.text(300, 285, "Each head gets 1,032 keys and 1,032 values.", 19, INK)
    p.write(out, "sg-extend")


def answers(out):
    p = Plate(
        292,
        "A repeat of all 1,033 positions",
        "The common 1,024 positions fit either page size. Of the remaining nine, SGLang can reuse eight more.",
    )
    p.label(30, 33, "ZOOM IN   /   LAST NINE POSITIONS")
    for y, name, hits in [(62, "SGLang", 8), (163, "vLLM", 0)]:
        p.text(32, y + 24, name, 18, INK, "start", bold=True)
        p.text(32, y + 46, f"page {1 if hits else 32}", 16, SOFT, "start")
        p.rect(127, y, 138, 55, MINT, TEAL, r=0)
        p.text(196, y + 34, "1,024", 20, TEAL, bold=True)
        for j in range(9):
            x = 279 + j * 33
            fill, col = (MINT, TEAL) if j < hits else (ROSE, RUST)
            p.rect(x, y, 29, 55, fill, col, r=2)
            p.text(x + 14, y + 34, "R" if j < hits else "F", 18, col, bold=True)
        p.text(
            568,
            y + 80,
            f"{1024 + hits:,} reused   /   {9 - hits} fresh",
            17,
            INK,
            "end",
        )
    p.text(32, 271, "R   reused", 17, TEAL, "start", bold=True)
    p.text(164, 271, "F   fresh", 17, RUST, "start", bold=True)
    p.write(out, "sg-pages")

    rows = json.loads((DATA / "stream-audit.json").read_text())
    p = Plate(
        382,
        "Which answers counted?",
        "Each row has 24 complete replies. Some miss the deadline and others name the wrong color first.",
    )
    p.label(30, 32, "QUALIFYING REPLIES   /   24 PER ROW")
    for x, label, fill, col in [
        (31, "On time, red", MINT, TEAL),
        (221, "Late, red", GOLD, INK),
        (380, "On time, blue", ROSE, RUST),
    ]:
        p.rect(x, 54, 16, 16, fill, col, 2)
        p.text(x + 24, 69, label, 17, col, "start")
    for i, engine in enumerate(["sglang", "vllm"]):
        for j, c in enumerate(("1", "2", "4")):
            y = 101 + i * 135 + j * 39
            pair = rows[engine]["by_concurrency"][c]
            p.text(
                30,
                y + 16,
                ("SGLang" if not i else "vLLM") + f"   × {c}",
                17,
                INK,
                "start",
                bold=True,
            )
            for u, row in enumerate(
                sorted(pair["cases"], key=lambda r: not r["qualifies"])
            ):
                fill, col = (
                    (MINT, TEAL)
                    if row["qualifies"]
                    else (GOLD, INK)
                    if row["label"] == "red"
                    else (ROSE, RUST)
                )
                x = 145 + 16 * u
                p.rect(x, y, 12, 19, fill, col, r=1)
            p.text(568, y + 16, pair["qualified"], 18, INK, "end", bold=True)
    p.path("M30 219 H568", RULE)
    p.text(
        30,
        365,
        "First text in 2 seconds. Complete in 4. Box color first.",
        17,
        SOFT,
        "start",
    )
    p.write(out, "sg-deadlines")

    p = Plate(
        349,
        "Would the application accept this?",
        "A fenced answer fails JSON parsing. A plain Paris object passes. An object constrained to Rome parses and gives the wrong answer.",
    )
    p.label(30, 32, "THE CAPITAL OF FRANCE")
    for x, word in [(418, "Parses"), (523, "Correct")]:
        p.text(x, 73, word, 17, SOFT, bold=True)
    for i, (title, content, a, b) in enumerate(
        [
            ("Plain answer", "Markdown wraps the object", "No", "Unscored"),
            ("Two string fields", "Paris, France", "Yes", "Yes"),
            ("Forced values", "Rome, Italy", "Yes", "No"),
        ]
    ):
        y = 92 + i * 82
        p.path(f"M30 {y - 4} H570", RULE)
        p.text(31, y + 27, title, 19, INK, "start", bold=True)
        p.text(31, y + 54, content, 18, SOFT, "start")
        for x, label in [(418, a), (523, b)]:
            col = TEAL if label == "Yes" else RUST if label == "No" else SOFT
            p.text(x, y + 39, label, 17, col, bold=True)
    p.write(out, "sg-grammar")


def batches(folder):
    p = Plate(
        492,
        "Who's in a batch? What can run at the same time?",
        "The captured prefill holds two sequences. An example of continuous "
        "batching adds a new reader while the first is decoding. Two schematic "
        "timelines show result processing before or during the next compute step.",
    )
    p.label(22, 28, "ONE RECORDED PREFILL BATCH", TEAL)
    for x, reader in ((22, 1), (310, 2)):
        p.node(x, 44, 268, 68, f"Reader {reader}", "1,032 hits + 1 fresh", MINT, TEAL)
    p.rule(134)
    p.label(22, 163, "CHANGING MEMBERSHIP  /  CHAPTER 4", TEAL)
    p.node(22, 180, 235, 69, "Step 4", "A decodes")
    p.arrow(263, 214, 330, TEAL)
    p.node(339, 180, 239, 69, "Step 5", "A decodes, B joins", MINT, TEAL)
    p.rule(270)
    p.label(22, 298, "SCHEDULING EXAMPLE  /  TIME MOVES RIGHT")
    p.text(22, 345, "Ordinary", 18, INK, "start", bold=True)
    p.text(22, 412, "Overlap", 18, INK, "start", bold=True)
    for y, x in ((319, 433), (386, 285)):
        for offset, label in ((137, "Compute 1"), (x, "Compute 2")):
            p.rect(offset, y, 141, 39, MINT, TEAL)
            p.text(offset + 70.5, y + 26, label, 18, TEAL, bold=True)
        result_y = y if y == 319 else y + 45
        p.rect(285, result_y, 141, 39, ROSE, RUST)
        p.text(355.5, result_y + 26, "Read result 1", 17, RUST)
    p.write(folder, "sg-batching")


def draw_sglang_figures(folder):
    batches(folder)
    opening(folder)
    service(folder)
    pressure(folder)
    cuts(folder)
    attention(folder)
    answers(folder)


if __name__ == "__main__":
    draw_sglang_figures(Path("art"))
