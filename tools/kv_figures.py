"""Generate the inline Chapter 5 plates from the recorded counters and trial rows."""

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

RUN = Path("lab/inference-results/phase05")
EX = Path("examples/kv")


def load(folder, name):
    return json.loads((folder / (name + ".json")).read_text())


def breakpoint_figure(out):
    p = Plate(
        358,
        "Which part of a review can travel to the next job?",
        "The same two pieces of text appear in both rows. Move the save point "
        "ahead of the folder and date to keep a shared prefix.",
    )
    p.label(24, 33, "TWO CODE REVIEWS")
    p.label(574, 33, "SCHEMATIC", SOFT, "end")
    p.rule(50)
    for y, color, x, label, detail in (
        (91, RUST, 559, "Save after the folder", "A different folder changes the saved prefix."),
        (235, TEAL, 328, "Save before the folder", "Both jobs can use the same opening."),
    ):
        p.label(24, y - 12, label.upper(), color)
        p.rect(24, y, 299, 53, MINT, TEAL)
        p.rect(333, y, 221, 53, GOLD, RULE)
        p.text(174, y + 34, "Tools + instructions", 21, INK, bold=True)
        p.text(443, y + 34, "Folder + date", 21, INK)
        p.path(f"M{x} {y - 8} v69", color, 3)
        p.circle(x, y - 8, 5, color)
        p.text(24, y + 90, detail, 20, INK, "start")
    p.rule(197)
    p.write(out, "kv-breakpoint")


def opening(out):
    p = Plate(
        342,
        "When the counter reaches zero",
        "The last reader departs. In this example the pool can give an idle block to the next matching request or overwrite it.",
    )
    p.label(24, 33, "ONE BLOCK IN THE POOL")
    p.label(574, 33, "A POSSIBLE HISTORY", SOFT, "end")
    p.rule(50)
    for i, (caption, sub, refs, fill, color) in enumerate(
        [
            ("A is reading", "The engine must keep it.", "1 reader", MINT, TEAL),
            ("A disconnects", "Space is available again.", "0 readers", GOLD, INK),
            (
                "B arrives in time",
                "The same prefix gets a hit.",
                "1 reader",
                MINT,
                TEAL,
            ),
        ]
    ):
        y = 68 + i * 78
        p.node(24, y, 158, 58, "Block 12", refs, fill, color)
        for j in range(4):
            p.rect(199 + 17 * j, y + 9, 12, 40, MINT, TEAL, 2)
        p.text(292, y + 23, caption, 21, INK, "start", bold=True)
        p.text(292, y + 48, sub, 17, SOFT, "start")
        if i < 2:
            p.down(102, y + 59, y + 75, SOFT)
    p.text(
        300, 322, "An unrelated allocation could have taken the space first.", 17, RUST
    )
    p.write(out, "kv-idle")


def geometry(out):
    g = load(RUN, "geometry")["geometry"]
    assert (g["query_heads"], g["kv_heads"], g["head_dim"], g["layers"]) == (
        14,
        2,
        64,
        24,
    )
    p = Plate(
        346,
        "Inside one position",
        "Each group of seven query heads uses a key and a value. There are 256 stored numbers per position in each of 24 layers.",
    )
    p.label(22, 30, "QWEN   /   ONE POSITION IN ONE LAYER")
    for i, (tint, col) in enumerate(((MINT, TEAL), (ROSE, RUST))):
        x = 24 + 285 * i
        p.rect(x, 55, 267, 180, tint, col)
        p.text(x + 134, 84, f"Queries {7 * i + 1} to {7 * i + 7}", 19, col, bold=True)
        for j in range(7):
            cx = x + 31 + j * 34
            p.circle(cx, 111, 10, PAPER, col)
            p.path(f"M{cx} 123 L{x + 133} 149", col, 1.4)
        for j, s in enumerate(("Key", "Value")):
            lx = x + 13 + 124 * j
            p.path(f"M{x + 133} 149 L{lx + 58} 165", col, 1.6)
            p.rect(lx, 165, 116, 56, PAPER, col)
            p.text(lx + 58, 188, s, 19, col, bold=True)
            p.text(lx + 58, 209, "64 numbers", 16, col)
    p.text(300, 271, "2 groups  ×  (64 + 64)  =  256 numbers", 21, INK, bold=True)
    p.text(300, 306, "256  ×  24 layers  ×  2 bytes  =  12 KiB", 22, TEAL, bold=True)
    p.text(300, 333, "The next position supplies new queries.", 17, SOFT)
    p.write(out, "kv-position")

    p = Plate(
        356,
        "The 65th position",
        "A block holds sixteen positions. Moving from 64 to 65 draws one whole block and leaves fifteen spaces.",
    )
    p.label(22, 32, "METAL   /   SIXTEEN POSITIONS PER BLOCK")
    p.rule(49)
    for i, entry in enumerate(load(RUN, "geometry")["calculated_examples"][:5]):
        y = 66 + i * 52
        n = entry["positions"]
        p.text(22, y + 24, f"{n:2} in", 18, INK, "start", MONO)
        for j in range(5):
            x = 92 + 71 * j
            if j >= entry["blocks"]:
                p.rect(x, y, 64, 33, PAPER, RULE, 3)
                continue
            for k in range(16):
                b = j * 16 + k
                f = (RUST if b == 64 else TEAL) if b < n else GOLD
                p.rect(x + (k % 8) * 8, y + (k // 8) * 17, 7, 16, f, f, 1, 0)
        p.text(
            577,
            y + 24,
            f"{entry['capacity_KiB']:.0f} KiB",
            19,
            RUST if n == 65 else INK,
            "end",
            MONO,
            True,
        )
    for x, t, c in [
        (26, "Occupied", TEAL),
        (191, "Position 65", RUST),
        (384, "Room to grow", GOLD),
    ]:
        p.rect(x, 322, 18, 18, c, RULE, 2)
        p.text(x + 28, 337, t, 17, INK, "start")
    p.write(out, "kv-fifth")

    p = Plate(
        336,
        "A continuous story in scattered pages",
        "Illustrative block table. The kernel can visit physical blocks 12, 3 and 27 in logical order.",
    )
    p.label(22, 31, "IN THE REQUEST")
    p.label(300, 31, "BLOCK TABLE", SOFT, "middle")
    p.label(578, 31, "IN THE POOL", SOFT, "end")
    p.rule(48)
    for i, (idx, dest) in enumerate([(12, 1), (3, 0), (27, 2)]):
        y = 70 + i * 74
        tint, col = [(MINT, TEAL), (ROSE, RUST), (GOLD, INK)][i]
        p.rect(22, y, 167, 51, tint, col)
        p.text(105, y + 32, f"Slots {i * 16 + 1} to {i * 16 + 16}", 19, col, bold=True)
        p.arrow(194, y + 25, 249, col)
        p.rect(255, y, 90, 51, PAPER, col)
        p.text(300, y + 32, idx, 21, col, font=MONO, bold=True)
        yf = 95 + dest * 74
        d = f"M350 {y + 25} C401 {y + 25} 402 {yf} 445 {yf}"
        p.path(d, PAPER, 7)
        p.path(d, col, 2.5)
        p.arrow(444, yf, 454, col)
        p.rect(460, yf - 25, 118, 51, tint, col)
        p.text(519, yf + 6, f"Block {idx}", 19, col, bold=True)
    p.text(300, 312, "Read in sequence order, even when the addresses jump.", 18, SOFT)
    p.write(out, "kv-pages")


def prefix(out):
    p = Plate(
        324,
        "Why the first token matters",
        "An early change alters the identity of every child. Changing the question leaves all three complete groups available.",
    )
    p.label(22, 29, "TOY CACHE   /   FOUR WORDS PER GROUP")
    p.rule(47)
    for i, (name, first, last) in enumerate(
        [
            ("Original record", "alpha", "A"),
            ("Change only the question", "alpha", "B"),
            ("Change word one", "new", "C"),
        ]
    ):
        y = 80 + 84 * i
        p.text(23, y - 10, name, 17, INK, "start", bold=True)
        for j, label in enumerate(
            [first + " … delta", "one … four", "red … white", "Q " + last]
        ):
            x = 22 + j * 153
            new = j == 3 or i == 2
            color = RUST if new else TEAL
            p.rect(x, y, 134 if j < 3 else 97, 40, ROSE if new else MINT, color)
            p.text(x + (67 if j < 3 else 48), y + 26, label, 18, color)
            if j < 3:
                p.arrow(x + 136, y + 20, x + 150, SOFT)
    p.text(300, 311, "Each group’s identity depends on what came before it.", 17, SOFT)
    p.write(out, "kv-chain")

    data = load(EX, "boundaries")
    rows = {r["label"]: r for r in data["rows"]}
    p = Plate(
        350,
        "Move an edit across a boundary",
        "A change at 32 spoils the first block. At 33 it preserves it. At 65 two complete blocks survive.",
    )
    p.label(24, 31, "ONE EDIT   /   96 POSITIONS")
    p.label(575, 31, "REUSED", TEAL, "end")
    p.rule(48)
    for i, label in enumerate(("edit 32", "edit 33", "edit 64", "edit 65")):
        y = 88 + i * 53
        pos = int(label.split()[1])
        p.text(24, y + 22, f"Edit {pos}", 18, INK, "start", bold=True)
        for j in range(3):
            x = 118 + j * 123
            hit = j * 32 < rows[label]["prefix_hits"]
            if i == 0:
                p.text(x + 57, 73, f"{32 * j + 1} to {32 * j + 32}", 16, SOFT)
            p.rect(x, y, 114, 33, MINT if hit else GOLD, TEAL if hit else RULE, 3)
            if (pos - 1) // 32 == j:
                loc = x + 3.5 + ((pos - 1) % 32) * 107 / 31
                p.path(f"M{loc} {y - 4} v41", RUST, 5)
            p.text(x + 57, y + 22, "reuse" if hit else "read", 17, TEAL if hit else INK)
        p.text(567, y + 23, rows[label]["prefix_hits"], 22, TEAL, "end", MONO, True)
    p.rule(301)
    p.path("M45 317 v21", RUST, 5)
    p.text(
        65, 334, "Only the marked ID changes. Count complete blocks.", 18, SOFT, "start"
    )
    p.write(out, "kv-edit")

    p = Plate(
        304,
        "The final input has work to do",
        "To predict the next token on a repeat, vLLM must process the final input. Appending one ID puts that input just beyond block three.",
    )
    p.label(22, 31, "WHERE DO WE GET THE FIRST PREDICTION?")
    p.rule(47)
    for i, label in enumerate(["repeat", "append"]):
        y = 91 + i * 113
        row = rows[label]
        p.text(24, y - 14, f"{row['tokens']} inputs", 19, INK, "start", bold=True)
        p.text(
            575,
            y - 14,
            f"{row['prefix_hits']} reused, {row['computed']} fresh",
            18,
            SOFT,
            "end",
        )
        for j in range(3):
            x = 24 + j * 128
            hit = j * 32 < row["prefix_hits"]
            col = TEAL if hit else RUST
            p.rect(x, y, 121, 46, MINT if hit else ROSE, col)
            p.text(x + 60, y + 29, f"{32 * j + 1} to {32 * j + 32}", 18, col, bold=True)
        if i:
            p.rect(408, y, 42, 46, ROSE, RUST)
            p.text(429, y + 29, "97", 18, RUST, bold=True)
        p.arrow(410 if not i else 458, y + 23, 482, RUST)
        p.text(536, y + 29, "scores", 18, RUST, bold=True)
    p.text(
        300, 285, "Green holds saved K and V. Rust shows the forward pass.", 17, SOFT
    )
    p.write(out, "kv-last")


def inventory(out):
    p = Plate(
        321,
        "One inventory, two questions",
        "Thirty-two complete blocks describe red boxes with blue contents. The next input IDs differ at 1,025.",
    )
    p.label(23, 31, "THE FIRST 1,024 POSITIONS")
    p.rect(22, 49, 556, 94, MINT, TEAL)
    p.text(
        300, 80, "Record 0. A red box contains three blue tokens.", 20, TEAL, bold=True
    )
    p.text(300, 109, "32 full blocks of 32 positions, ending in “Question:”", 17, TEAL)
    for i in range(32):
        p.rect(45 + 16 * i, 120, 13, 12, TEAL, TEAL, 1, 0)
    for j, (label, question, detail) in enumerate(
        [
            ("Reader A", "Name the color of the boxes.", "9 more IDs"),
            ("Reader B", "What color are the tokens?", "8 more IDs"),
        ]
    ):
        x = 22 + 285 * j
        p.down(x + 135, 144, 178, SOFT)
        p.rect(x, 183, 271, 108, ROSE, RUST)
        p.text(x + 135, 210, label, 17, RUST, bold=True)
        p.text(x + 135, 242, question, 17, INK, bold=True)
        p.text(x + 135, 272, detail, 18, RUST)
    p.write(out, "kv-inventory")

    data = load(EX, "replication")
    p = Plate(
        315,
        "The first token and the last",
        "The second question to the same inventory. The wait for the first text shrinks while generation still takes time.",
    )
    p.label(21, 33, "READER B   /   CLIENT CLOCK")
    p.label(577, 33, "MEDIANS IN MS", SOFT, "end")
    p.rule(50)
    for i, mode in enumerate(["off", "on"]):
        y = 103 + 94 * i
        rows = [r for r in data["runs"][mode]["rows"] if r["label"].endswith("-warm")]
        first, total = [
            median(r[k] for r in rows)
            for k in ("client_first_text_ms", "client_total_ms")
        ]
        p.text(24, y - 13, "Reuse " + mode, 18, INK, "start", bold=True)
        p.text(
            576, y - 13, f"First {first:,.0f}     Finish {total:,.0f}", 18, INK, "end"
        )
        p.rect(24, y, first * 0.19, 34, RUST, RUST, 2, 0)
        p.rect(24 + first * 0.19, y, (total - first) * 0.19, 34, TEAL, TEAL, 2, 0)
        p.path(f"M24 {y + 39} h552", RULE, 1)
    for x, color, name in [
        (24, RUST, "Until first text"),
        (277, TEAL, "Until the stream ends"),
    ]:
        p.rect(x, 257, 18, 18, color, color, 2)
        p.text(x + 30, 273, name, 18, INK, "start")
    p.text(300, 301, "The bars connect two median timestamps in each run.", 16, SOFT)
    p.write(out, "kv-wait")


def pressure(out):
    p = Plate(
        313,
        "When two answers grow",
        "With 84 usable blocks two 1,280-position prompts fit. The pair requires 88 blocks if both answers advance to their last forward together.",
    )
    p.label(23, 31, "TWO READERS   /   32 MiB")
    p.label(575, 31, "84 USABLE BLOCKS", RUST, "end")
    p.rule(48)
    for i, (title, n) in enumerate(
        [("Both prompts", 40), ("16 outputs each", 41), ("128 outputs each", 44)]
    ):
        y = 92 + i * 76
        p.text(24, y - 11, title, 19, INK, "start", bold=True)
        p.text(
            576,
            y - 11,
            f"{n} + {n} = {2 * n}",
            18,
            RUST if i == 2 else SOFT,
            "end",
            MONO,
        )
        for j in range(88):
            color = (
                RULE if j >= n * 2 else (RUST if j >= 84 else (TEAL if j < n else INK))
            )
            p.rect(25 + 6.2 * j, y, 5, 24, color, color, 1, 0)
        p.path(f"M545 {y - 6} v36", RUST, 2)
    p.text(
        300,
        302,
        "The red tip needs four more blocks than this pool can offer.",
        17,
        RUST,
    )
    p.write(out, "kv-room")

    data = load(RUN, "iterations32")["rows"]
    p = Plate(
        363,
        "A zero in the middle of the job",
        "KV usage during the first long pair. Between steps 87 and 88 one request stops decoding. It returns with 62 context positions at step 151.",
    )
    p.label(22, 31, "ACTIVE KV   /   FIRST LONG PAIR")

    def x(t):
        return 79 + 2.49 * (t - 21)

    def y(v):
        return 242 - 1.46 * v

    for level in (0, 50, 100):
        p.path(f"M78 {y(level)} H570", RULE, 1.4)
        p.text(67, y(level) + 5, f"{level}%", 16, SOFT, "end")
    p.path(
        "M" + " L".join(f"{x(i):.2f} {y(v):.2f}" for i, _, _, v in data[21:217]),
        TEAL,
        3,
    )
    for i in [21, 87, 150, 216]:
        p.text(x(i), 266, i, 16, SOFT)
        p.circle(x(i), y(data[i][3]), 4, TEAL)
    for i, (a, b, title) in enumerate(
        [(27, 87, "Two decode"), (88, 150, "One decodes"), (152, 216, "One decodes")]
    ):
        p.rect(x(a), 278, x(b) - x(a), 34, MINT if not i else GOLD, RULE, 4)
        p.text((x(a) + x(b)) / 2, 301, title, 17, INK)
    p.text(x(87) - 6, 71, "87   Full", 18, TEAL, "end", bold=True)
    p.down(x(87), 54, 89, TEAL)
    p.circle(x(151), y(data[151][3]), 5, RUST)
    p.text(x(151) + 9, 92, "151   Resume", 18, RUST, "start", bold=True)
    p.text(x(151) + 9, 117, "62 positions", 17, RUST, "start")
    p.down(x(151), 77, 157, RUST)
    p.text(300, 344, "Engine iteration", 18, SOFT)
    p.write(out, "kv-interruption")


def handoff(out):
    p = Plate(
        320,
        "Carry the first 37 positions to a second process",
        "The writer exits. A second process reads a file, appends the last input and selects the first token.",
    )
    p.label(23, 32, "SMOLLM2   /   38 PROMPT POSITIONS")
    p.rule(48)
    p.node(24, 69, 206, 69, "Writer", "Positions 1 to 37", MINT, TEAL)
    p.arrow(237, 103, 315, SOFT)
    p.node(322, 69, 254, 69, "Tensor file", "30 pairs of K and V", GOLD, INK)
    p.down(449, 140, 205, SOFT)
    p.text(25, 178, "The writer exits.", 19, SOFT, "start")
    p.text(25, 204, "The files stay.", 19, SOFT, "start")
    p.node(322, 213, 254, 72, "Reader", "Restore 37, process #38", MINT, TEAL)
    p.arrow(315, 249, 236, SOFT)
    p.node(24, 213, 206, 72, "Predict “A”", "Next input is A", ROSE, RUST)
    p.write(out, "kv-handoff")


def transfer_cost(out):
    data = load(RUN.parent / "phase05-transfer", "transfer-benchmark")
    p = Plate(
        368,
        "Is a local copy worth reading?",
        "Each pair of bars uses the same CPU clock. Only the prefix length changes. At 512 positions reading and restoring saved state wins all eight pairs.",
    )
    p.label(22, 31, "TIME TO THE FIRST CHOICE   /   CPU")
    p.rule(47)
    for i, n in enumerate([4, 32, 128, 512]):
        y = 75 + i * 63
        p.text(80, y + 23, n, 19, INK, "end", MONO, True)
        rows = [r for r in data["trials"] if r["prefix_length"] == n]
        for j, (key, color) in enumerate([("recomputed", RUST), ("restored", TEAL)]):
            ms = median(r[key]["ready_ms"] for r in rows)
            p.rect(98, y + 22 * j, ms * 1.92, 15, color, color, 2, 0)
            p.text(109 + ms * 1.92, y + 22 * j + 13, f"{ms:.1f} ms", 16, color, "start")
    p.rule(320)
    p.label(23, 349, "Prefix IDs")
    for x, color, s in [(166, RUST, "Recompute"), (360, TEAL, "Read and restore")]:
        p.rect(x, 334, 17, 17, color, color, 2)
        p.text(x + 25, 349, s, 17, INK, "start")
    p.write(out, "kv-cost")


def birds(out):
    """Read the five unrelated visits in each server run, excluding warm-up."""
    p = Plate(
        314,
        "Faster, then slower, with zero hits",
        "For the same unrelated question, enabling caching coincides with a shorter wait in two comparisons and a longer one in the third. All thirty visits computed every position.",
    )
    p.label(23, 30, "BIRD QUESTION   /   CHANGE IN MEDIAN SERVER TTFT")
    p.rule(47)
    p.text(296, 79, "Faster with reuse on", 16, TEAL, "middle", bold=True)
    p.text(485, 79, "Slower with reuse on", 16, RUST, "middle", bold=True)
    p.path("M382 96 V261", SOFT, 1.8)
    for i, (label, pair) in enumerate(
        [
            ("Off first", {k: load(RUN, k) for k in ("on", "off")}),
            ("On first", load(EX, "replication")["runs"]),
            ("On first again", load(EX, "recheck")["runs"]),
        ]
    ):
        times = {}
        for key, run in pair.items():
            rows = [r for r in run["rows"] if r["label"].endswith("-unrelated")]
            if len(rows) != 5 or any(
                r["prefix_hits"] != 0 or r["computed"] != 1032 for r in rows
            ):
                raise ValueError("Bird controls must show five complete misses")
            times[key] = median(r["server_ttft_ms"] for r in rows)
        change = times["on"] - times["off"]
        y = 122 + 54 * i
        p.text(23, y + 6, label, 18, INK, "start", bold=True)
        point = 382 + 0.92 * change
        color = RUST if change > 0 else TEAL
        p.path(f"M382 {y} H{point}", color, 5)
        p.circle(point, y, 6, color)
        p.text(
            min(382, point) - 14,
            y + 6,
            f"{change:+.0f} ms",
            17,
            color,
            "end",
            MONO,
            True,
        )
    p.text(382, 280, "0", 16, SOFT)
    p.text(300, 304, "All 30 visits computed the whole prompt.", 17, INK)
    p.write(out, "kv-birds")


def shelf(out):
    from inspect_kv import replay_toy

    p = Plate(
        340,
        "The missing first block",
        "Three blocks from another tenant take two empty slots and evict A1. A2 and A3 remain in the eight-slot pool but a prefix lookup must start at A1.",
    )
    _, states, _, capacity, _ = replay_toy()
    p.label(26, 34, "OLDEST")
    p.arrow(119, 28, 470, SOFT)
    p.label(574, 34, "NEWEST", SOFT, "end")
    for i, name in ((2, "Before the second tenant arrives"), (3, "After three new blocks arrive")):
        y = 70 + 100 * (i - 2)
        p.text(25, y, name, 19, INK, "start", bold=True)
        keys, _ = states[i]
        for j in range(capacity):
            x = 24 + 70 * j
            key = keys[j] if j < len(keys) else ""
            line, tint = {
                "A": (TEAL, MINT), "X": (SOFT, PAPER),
                "B": (RUST, ROSE), "": (RULE, PAPER),
            }[key[:1]]
            p.rect(x, y + 13, 60, 44, tint, line, 5)
            p.text(x + 30, y + 42, key, 19, line, font=MONO, bold=True)
    p.path("M25 236 v8 h128 v-8", TEAL)
    p.text(25, 274, "Two pieces of A still have a place.", 19, TEAL, "start", bold=True)
    p.text(25, 308, "Without A1 the lookup stops before it can use either.", 18, INK, "start")
    p.write(out, "kv-shelf")


def draw_kv_figures(folder):
    for draw in (
        opening,
        geometry,
        prefix,
        breakpoint_figure,
        shelf,
        inventory,
        birds,
        pressure,
        handoff,
        transfer_cost,
    ):
        draw(folder)


if __name__ == "__main__":
    draw_kv_figures(Path("art"))
