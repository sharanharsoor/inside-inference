"""Chapter 7. The two paths the decoder might follow."""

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

DATA = Path("lab/inference-results/phase07")
REPEAT = Path("examples/draft/repeat")


def recording(folder, filename):
    return json.loads((folder / (filename + ".json")).read_text())


def chips(p, y, words, colors, width=102, left=32, height=47):
    for i, (word, c) in enumerate(zip(words, colors)):
        x = left + i * (width + 6)
        bg = {TEAL: MINT, RUST: ROSE, INK: GOLD, SOFT: PAPER}[c]
        p.rect(x, y, width, height, bg, c)
        p.text(x + width / 2, y + height / 2 + 6, word, 17, c, font=MONO, bold=True)


def pencil(folder, data):
    p = Plate(
        292,
        "An exact beginning and an open ending",
        "The prefix is settled. A pencil draft of the next four words needs checking.",
    )
    p.label(30, 36, "WHAT WE HAVE ALREADY READ", TEAL)
    p.rect(30, 54, 126, 55, MINT, TEAL)
    p.text(93, 88, "Prompt", 20, TEAL, bold=True)
    p.arrow(159, 81, 194)
    chips(p, 54, ["The", "red", "fox"], [TEAL] * 3, 117, 202, 55)
    p.path("M506 115 V133 Q506 146 494 146 H53 Q39 146 39 160 V182", SOFT, 2, "5 5")
    p.down(39, 175, 201, SOFT)
    p.label(63, 181, "WHAT WE COULD WRITE IN PENCIL", RUST)
    chips(
        p,
        205,
        [
            x.strip()
            for x in data["greedy"][0]["speculative"]["trace"][3]["proposal_tokens"]
        ],
        [RUST] * 4,
        129,
        31,
    )
    p.write(folder, "draft-pencil")

    p = Plate(
        371,
        "Which words can each position see?",
        "The target makes five predictions. The first has seen only the confirmed prefix. Each later position sees one additional draft word.",
    )
    p.label(30, 33, "INPUT THROUGH THIS POSITION")
    p.label(531, 33, "PREDICT", TEAL, "end")
    names = ["fox", "jumps", "over", "the", "brown"]
    for i in range(5):
        y = 53 + i * 54
        for j, u in enumerate(names):
            x = 29 + j * 76
            p.rect(x, y, 70, 42, MINT if i >= j else PAPER, TEAL if i >= j else RULE, 4)
            if i >= j:
                p.text(x + 35, y + 27, u, 17, TEAL, bold=i == j)
            else:
                p.path(f"M{x + 29} {y + 21} h12", RULE, 2)
        p.arrow(411, y + 21, 447)
        p.rect(454, y, 113, 42, GOLD if i == 4 else PAPER, INK)
        p.text(510, y + 28, (names + ["dog"])[i + 1], 19, INK, bold=True)
    p.text(
        30, 349, "Every row can also see everything before “fox”.", 18, SOFT, "start"
    )
    p.write(folder, "draft-mask")

    p = Plate(
        320,
        "The fork after table",
        "The predictions following handles belong to the discarded branch. Only the comma follows the confirmed text.",
    )
    p.label(31, 34, "WHICH QUESTION DID THE TARGET ANSWER?")
    p.node(31, 125, 120, 64, "table", "confirmed", PAPER)
    p.path("M151 157 H171 Q190 157 190 138 V102 Q190 83 209 83 H233", RUST, 3)
    p.node(232, 60, 130, 47, "handles", fill=ROSE, color=RUST)
    p.arrow(365, 83, 401, RUST)
    p.node(409, 60, 159, 47, "collisions", fill=ROSE, color=RUST)
    p.text(232, 133, "Scored after a wrong guess", 17, RUST, "start")
    p.path("M151 157 H171 Q190 157 190 176 V212 Q190 231 209 231 H233", TEAL, 3)
    p.node(232, 204, 130, 54, "comma", fill=MINT, color=TEAL)
    p.arrow(365, 231, 401, TEAL, True)
    p.node(409, 204, 159, 54, "also", fill=MINT, color=TEAL)
    p.text(232, 287, "Scored on the following call", 17, TEAL, "start")
    p.write(folder, "draft-fork")


def repair(folder):
    p = Plate(
        350,
        "The pending comma",
        "The call starts at forty positions, extends to forty-four, and drops the three guesses. The comma joins the cache on the next call.",
    )
    p.label(30, 34, "THE LAST FIVE SLOTS OF THIS WINDOW")
    for j, n in enumerate(range(40, 45)):
        p.text(175 + j * 87, 67, n, 16, SOFT, font=MONO)
    for i, (label, row, kinds) in enumerate(
        [
            ("Before", ["hash"], [TEAL]),
            (
                "Scored",
                ["hash", "table", "handles", "collisions", "."],
                [TEAL, TEAL, RUST, RUST, RUST],
            ),
            ("Cropped", ["hash", "table"], [TEAL, TEAL]),
            ("Next call", ["hash", "table", ","], [TEAL] * 3),
        ]
    ):
        y = 79 + i * 54
        p.label(28, y + 28, label)
        for j in range(5):
            x = 134 + j * 87
            if j >= len(row):
                p.rect(x, y, 82, 42, PAPER, RULE)
                continue
            c = kinds[j]
            p.rect(x, y, 82, 42, MINT if c == TEAL else ROSE, c)
            p.text(x + 41, y + 27, row[j], 15 if len(row[j]) > 8 else 16, c, bold=True)
    p.text(29, 325, "Slot 42 changes from a guess to the correction.", 18, INK, "start")
    p.write(folder, "draft-crop")

    d = recording(REPEAT.parent, "repair")
    p = Plate(
        322,
        "Right length, wrong history",
        "Both caches get the same next input. The resulting distributions favor different tokens.",
    )
    for x, name in [(32, "SLOT 42"), (230, "SLOT 43"), (399, "NEXT CHOICE")]:
        p.label(x, 36, name)
    for i, r in enumerate(d["rows"]):
        y = 61 + i * 111
        col, bg = (RUST, ROSE) if i else (TEAL, MINT)
        p.node(
            32,
            y,
            141,
            66,
            "handles" if i else "comma",
            "stale" if i else "corrected",
            bg,
            col,
        )
        p.arrow(180, y + 33, 213)
        p.node(220, y, 126, 66, "also", "forced", GOLD)
        p.arrow(352, y + 33, 386)
        p.node(
            394,
            y,
            175,
            66,
            r["last"]["text"].strip(),
            f"{r['last']['probability']:.2%}",
            bg,
            col,
        )
    p.rule(257)
    p.text(300, 294, "43 cached positions in both histories", 20, INK, bold=True)
    p.write(folder, "draft-stale")


def clocks(folder):
    recorded = recording(DATA, "cached-draft")
    p = Plate(
        339,
        "One square per target call",
        "The number on the square is the number of IDs committed in that call, including any bonus.",
    )
    p.label(30, 32, "HOW MANY IDS DID EACH CALL ADD?")
    for i, c in enumerate(recorded["cases"]):
        y = 53 + i * 127
        p.text(30, y + 19, ("Copy", "Explain")[i], 19, INK, "start", bold=True)
        steps = c["trials"][0]["draft"]["trace"]
        p.text(
            565,
            y + 19,
            f"{len(steps)} calls for {len(c['expected'])} IDs",
            17,
            SOFT,
            "end",
        )
        for j, t in enumerate(steps):
            color = TEAL if t["kept"] else RUST if t["draft"] else SOFT
            x = 31 + j * 36
            p.rect(
                x,
                y + 34,
                31,
                42,
                MINT if color == TEAL else ROSE if color == RUST else PAPER,
                color,
                5,
            )
            p.text(x + 15.5, y + 62, len(t["emitted"]), 19, color, bold=True)
            if t["draft"]:
                p.text(
                    x + 15.5,
                    y + 99,
                    f"{t['kept']}/{len(t['draft'])}",
                    15,
                    color,
                    bold=True,
                )
    p.text(30, 315, "Below a square, guesses kept / guesses made.", 17, SOFT, "start")
    p.write(folder, "draft-calls")

    p = Plate(
        385,
        "Paired time saved in milliseconds",
        "Every copying pair is faster with the draft. Every explanation pair is slower in both runs.",
    )
    p.label(31, 34, "ORDINARY TIME MINUS TIME WITH GUESSES (ms)")
    p.text(168, 72, "Explain · longer wait", 18, RUST, bold=True)
    p.text(455, 72, "Copy · shorter wait", 18, TEAL, bold=True)
    for n in [-30, -15, 0, 15, 30]:
        x = 306 + n * 7.35
        p.path(f"M{x} 97 V297", INK if n == 0 else RULE, 2 if n == 0 else 1)
        p.text(x, 320, str(n), 16, SOFT)
    for i, src in enumerate((recorded, recording(REPEAT, "cached-draft"))):
        y = 117 + i * 96
        for j, c in enumerate(src["cases"]):
            for k, t in enumerate(c["trials"]):
                v = t["paired_savings_ms"]
                p.circle(
                    round(306 + v * 7.35, 2), y + 12 * k, 5, TEAL if j == 0 else RUST
                )
        p.text(292, y + 35, ("Original", "Repeat")[i], 16, SOFT, "end", bold=True)
    p.rule(193)
    p.text(300, 362, "Six pairs per task in each run", 18, INK)
    p.write(folder, "draft-times")

    p = Plate(
        314,
        "How much work is at risk?",
        "After a miss the adaptive policy returns to one guess. A fixed cap of four wastes eight positions on the explanation.",
    )
    p.label(30, 34, "EXPLANATION    /    GUESSES PER CALL")
    for i, (name, n) in enumerate(
        zip(["Call 4", "Call 10", "Call 14"], [192, 335, 478])
    ):
        p.text(n, 78, name, 18, SOFT, bold=True)
    for i, (name, counts) in enumerate(
        [("Fixed 4", [3, 4, 2]), ("Adaptive", [3, 1, 1]), ("Fixed 1", [1, 1, 1])]
    ):
        y = 99 + i * 53
        p.label(32, y + 23, name, INK)
        for j, k in enumerate(counts):
            for m in range(k):
                good = j == 2 and m == 0
                x = 192 + 143 * j - k * 15 + 30 * m
                p.rect(x, y, 25, 32, MINT if good else ROSE, TEAL if good else RUST, 3)
                p.text(
                    x + 12,
                    y + 22,
                    "+" if good else "×",
                    18,
                    TEAL if good else RUST,
                    bold=True,
                )
    p.text(30, 286, "Each policy keeps the comma on call 14.", 19, TEAL, "start")
    p.write(folder, "draft-depth")


def probabilities(folder, model):
    p = Plate(
        328,
        "Return four rejected tickets",
        "In units of one tenth, keep two As, three Bs and a C. Move the remaining four units to A and C in a three to one ratio.",
    )
    p.label(31, 34, "EXPECTED MASS IN TENTHS")
    for y, label, row in [
        (60, "Draft", "AABBBBBBBC"),
        (148, "Keep", "AABBB....C"),
        (236, "Final", "AABBBAAACC"),
    ]:
        p.label(32, y + 27, label)
        for j, c in enumerate(row):
            x = 119 + 45 * j
            col = {"A": TEAL, "B": INK, "C": RUST, ".": SOFT}[c]
            p.rect(
                x, y, 39, 42, {"A": MINT, "B": GOLD, "C": ROSE, ".": PAPER}[c], col, 4
            )
            p.text(x + 19.5, y + 28, c if c != "." else "?", 19, col, bold=True)
    for x in (363, 408, 453, 498):
        p.down(x, 108, 141, RUST)
        p.down(x, 197, 229, TEAL)
    p.text(
        32,
        307,
        "Of the four replacements, A gets three and C gets one.",
        17,
        SOFT,
        "start",
    )
    p.write(folder, "draft-sampling")

    p = Plate(
        273,
        "Thirty-six bytes per group",
        "Each of the 64 codes uses a nibble. The scale and bias each add another two bytes.",
    )
    p.label(29, 34, "ONE GROUP OF 64 WEIGHTS")
    for j in range(36):
        x = 30 + 15 * j
        c = TEAL if j < 32 else RUST
        p.rect(x, 73, 13, 68, MINT if j < 32 else ROSE, c, 2, 1)
        if j < 32:
            p.path(f"M{x} 107 h13", TEAL, 1)
    p.text(30, 173, "32 bytes of codes", 18, TEAL, "start", bold=True)
    p.text(567, 173, "Scale + bias   4 bytes", 18, RUST, "end", bold=True)
    p.path("M540 149 v5", RUST, 2)
    p.rect(30, 199, 540, 50, GOLD, GOLD)
    p.text(300, 231, "36 × 8 ÷ 64 = 4.5 bits per grouped weight", 20, INK, bold=True)
    p.write(folder, "draft-group")

    p = Plate(
        336,
        "Four wins for A",
        "The probability of A changes across the four projection settings even though it wins every time.",
    )
    p.label(30, 33, "PROBABILITY OF THE FIRST TOKEN A")
    for i, (r, label) in enumerate(
        zip(
            model["precision"]["cases"],
            ["Original", "8 bits  /  576", "4 bits  /  576", "4 bits  /  64"],
        )
    ):
        y = 58 + i * 58
        p.text(31, y + 25, label, 17, INK, "start", bold=True)
        p.rect(172, y, 303, 35, GOLD, GOLD, 2)
        p.rect(
            172, y, 303 * r["top_probability"], 35, TEAL if i == 0 else RUST, "none", 2
        )
        p.text(566, y + 25, f"{r['top_probability']:.2%}", 18, INK, "end", font=MONO)
    p.text(
        32,
        310,
        "Each row changes only Q, K and V projection weights.",
        17,
        SOFT,
        "start",
    )
    p.write(folder, "draft-winner")


def move(folder, model):
    p = Plate(
        305,
        "A smaller file and a full-size working cache",
        "Each int8 vector is accompanied by a scale. The working vector is reconstructed as float32.",
    )
    p.label(30, 36, "ONE KEY VECTOR    /    64 COORDINATES")
    for i, (size, name, bytes_) in enumerate(
        [(256, "Original", 256), (68, "On disk", 68), (256, "Restored", 256)]
    ):
        y = 61 + 63 * i
        p.text(32, y + 26, name, 18, INK, "start", bold=True)
        p.rect(154, y, 1.2 * size, 39, MINT, TEAL, 3)
        if i == 1:
            p.rect(154 + 1.2 * 64, y, 4.8, 39, ROSE, RUST, 0)
        p.text(564, y + 26, f"{bytes_} B", 18, INK, "end", font=MONO)
    p.text(30, 278, "The 68 bytes include one four-byte scale.", 18, SOFT, "start")
    p.write(folder, "draft-store")

    p = Plate(
        319,
        "The fourth tile changes the units",
        "The maximum score rises at the fourth tile. Rescale the old contributions before adding the new ones.",
    )
    p.label(30, 34, "ONE QUERY    /    38 KEYS")
    chunks = model["attention"]["tile_checks"][1]["trace"]
    x = 33
    for i, r in enumerate(chunks):
        w = 14 * r["tokens"] - 5
        col = RUST if i == 3 else TEAL
        p.rect(x, 58, w, 57, ROSE if i == 3 else MINT, col)
        p.text(
            x + w / 2,
            92,
            str(r["start"]) + ".." + str(r["start"] + r["tokens"] - 1),
            17,
            col,
            bold=True,
        )
        p.text(x + w / 2, 146, f"{r['running_max']:.3f}", 17, col, font=MONO)
        x += w + 5
    p.text(31, 183, "Running maximum after each group", 17, SOFT, "start")
    p.path("M424 157 V203", RUST, 2)
    p.rect(33, 205, 530, 89, GOLD, GOLD)
    p.text(298, 238, "e^(3.19737 − 3.34513) ≈ 0.86264", 21, INK, font=MONO)
    p.text(298, 273, "Apply to both old sums before adding keys 24 to 31.", 17, INK)
    p.write(folder, "draft-tile")

    p = Plate(
        347,
        "Three pieces, one sum",
        "Three input slices yield three overlapping contributions to the same 38 by 576 output.",
    )
    p.label(30, 34, "SPLIT THE INPUT FEATURES INTO THIRDS")
    for i in range(3):
        x = 33 + 181 * i
        p.node(x, 54, 171, 51, "38 × 192", fill=MINT, color=TEAL)
        p.down(x + 85, 109, 138)
        p.node(x, 145, 171, 68, "38 × 576", "partial " + str(i + 1), GOLD)
        p.path(f"M{x + 85} 213 V231 H299")
    p.down(299, 231, 250)
    p.node(125, 255, 350, 69, "Add all three", "38 × 576 complete output", MINT, TEAL)
    p.write(folder, "draft-sum")

    p = Plate(
        325,
        "One decision at two link speeds",
        "Moving 24 MiB plus setup can be cheaper or more expensive than waiting six milliseconds.",
    )
    p.label(30, 35, "WAIT HERE OR MOVE 24 MiB?")
    for i, (label, delay) in enumerate(
        [("Wait", 6), ("10 GiB/s", 1000 * 24 / 10240), ("2 GiB/s", 1000 * 24 / 2048)]
    ):
        y = 63 + i * 66
        p.label(31, y + 30, label, INK)
        x = 121
        if i:
            p.rect(x, y, 50, 44, GOLD, SOFT, 0)
            x += 50
        p.rect(
            x, y, delay * 25, 44, MINT if i != 2 else ROSE, TEAL if i != 2 else RUST, 0
        )
        p.text(
            566,
            y + 28,
            f"{delay + (2 if i else 0):.2f} ms",
            17,
            INK,
            "end",
            bold=True,
        )
    p.path("M271 56 V251", INK, 1.5, "4 4")
    p.text(
        30,
        287,
        "Gold adds 2 ms of setup. The dashed line marks 6 ms.",
        17,
        SOFT,
        "start",
    )
    p.write(folder, "draft-move")


def experts(folder):
    p = Plate(
        500,
        "Four choices for a single request",
        "In this hypothetical deployment the gateway selects Tutor, the picker "
        "chooses its second replica and the scheduler combines the new prompt "
        "with a decode. Tokens within the new prompt visit different experts.",
    )
    p.label(22, 30, "DESIGN EXAMPLE  /  ONE PYTHON QUESTION")
    choices = (
        ("Gateway policy", "Which model?", "Tutor"),
        ("Endpoint picker", "Which copy?", "Replica 2"),
        ("Scheduler", "Which work fits?", "Our prompt + a decode"),
    )
    for i, (title, label, result) in enumerate(choices):
        y = 49 + 82 * i
        p.text(22, y + 23, title, 21, INK, "start", bold=True)
        p.text(22, y + 47, label, 18, SOFT, "start")
        p.arrow(208, y + 29, 260)
        p.node(271, y, 306, 58, result, "", MINT, TEAL)
        if i < 2:
            p.down(424, y + 59, y + 78, TEAL)
    p.rule(296)
    p.label(22, 326, "INSIDE ONE SPARSE LAYER  /  OUR PROMPT", RUST)
    for y, pos, expert, vector in ((341, 17, 3, "(-1, -1)"), (403, 18, 1, "(2, 0)")):
        p.text(22, y + 29, f"Position {pos}", 19, INK, "start", bold=True)
        p.text(180, y + 29, vector, 17, SOFT, font=MONO)
        p.arrow(236, y + 22, 273, RUST)
        p.node(283, y, 122, 44, f"Expert {expert}", "", ROSE, RUST)
        p.arrow(413, y + 22, 446, RUST)
        p.text(461, y + 29, "New vector", 19, INK, "start")
    p.text(300, 482, "Both vectors continue through Tutor.", 18, SOFT)
    p.write(folder, "draft-experts")


def draw_draft_figures(folder):
    experts(folder)
    model = recording(DATA, "model-lab")
    pencil(folder, model)
    repair(folder)
    clocks(folder)
    probabilities(folder, model)
    move(folder, model)


if __name__ == "__main__":
    draw_draft_figures(Path("art"))
