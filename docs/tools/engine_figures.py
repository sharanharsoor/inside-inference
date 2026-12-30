"""Chapter 4. Draw the short schedules, then plot client measurements on their own clocks."""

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

DATA = Path("lab/inference-results/phase04")
EX = Path("examples/engine")


def read(folder, name):
    return json.loads((folder / f"{name}.json").read_text())


def invitation(out):
    p = Plate(
        321,
        "When can B begin?",
        "In a fixed batch, B waits for A to finish. In the second schedule B enters at the next step, finishes and leaves while A keeps working.",
    )
    p.label(26, 32, "SAME TWO ARRIVALS  /  ILLUSTRATION")
    for y, title, starts in [
        (68, "Freeze the batch until A finishes", 6),
        (208, "Reconsider membership after each step", 2),
    ]:
        p.text(26, y, title, 21, INK, "start", bold=True)
        for i in range(8):
            x = 68 + i * 63
            if i < 6:
                p.rect(x, y + 12, 56, 35, MINT, TEAL, 4)
                p.text(x + 28, y + 36, f"A{i + 1}", 19, TEAL, font=MONO, bold=True)
            if starts <= i < starts + 2:
                p.rect(x, y + 54, 56, 35, ROSE, RUST, 4)
                p.text(
                    x + 28, y + 78, f"B{i - starts + 1}", 19, RUST, font=MONO, bold=True
                )
        if starts == 6:
            p.arrow(198, y + 72, 438, SOFT, True)
            p.rect(234, y + 56, 166, 31, PAPER, PAPER)
            p.text(317, y + 78, "B is waiting", 19, RUST)
        else:
            p.text(411, y + 78, "B has left", 19, SOFT)
    p.write(out, "engine-join")


def processes(out):
    p = Plate(
        452,
        "Two doors into the same engine design",
        "The API server receives HTTP. An offline caller invokes LLM.chat. In these separate runs a frontend talks to EngineCore over ZeroMQ. Single-device Metal execution uses a worker, a runner and MLX.",
    )
    p.label(24, 31, "TWO SEPARATE LAUNCHES  /  APPLE SILICON")
    p.node(24, 49, 264, 64, "HTTP client", "POST to port 8010")
    p.node(312, 49, 264, 64, "Python application", "llm.chat(messages)")
    p.down(156, 114, 142)
    p.down(444, 114, 142)
    p.node(24, 145, 264, 64, "vLLM API server", "AsyncMPClient", MINT, TEAL)
    p.node(312, 145, 264, 64, "Offline frontend", "SyncMPClient", MINT, TEAL)
    for x in (156, 444):
        p.down(x, 211, 264, TEAL)
        p.path(f"M{x + 18} 264 V213 l-6 9 m6 -9 l6 9", TEAL)
    p.text(306, 245, "ZeroMQ", 19, TEAL, bold=True)
    p.rect(24, 268, 552, 156, GOLD, INK)
    p.label(42, 296, "ENGINECORE PROCESS", INK)
    p.text(43, 325, "Scheduler and KV cache manager", 21, INK, "start", bold=True)
    p.path("M43 341 H555", RULE)
    p.text(43, 372, "Metal worker", 19, INK, "start")
    p.arrow(167, 366, 200)
    p.text(217, 372, "Model runner", 19, INK, "start")
    p.arrow(341, 366, 374)
    p.text(391, 372, "MLX on GPU", 19, INK, "start")
    p.text(43, 403, "One local execution path in each run", 17, SOFT, "start")
    p.write(out, "engine-processes")


def steps(out):
    rows = read(DATA, "batching")["engine_steps"]
    mixed = [r["step"] for r in rows if r["prefills"] and r["decodes"]]
    assert (
        mixed == [5] and sum(r["decodes"] == 2 for r in rows) == 23 and len(rows) == 256
    )
    p = Plate(
        323,
        "Where B fits in 256 iterations",
        "A advances from step zero through 255. B contributes prompt work in step five, then decodes in steps six to 28. The last 227 steps contain A alone.",
    )
    p.label(23, 31, "METAL  /  THE FIRST THIRTY STEPS")
    p.text(24, 91, "A", 20, TEAL, bold=True)
    p.text(24, 133, "B", 20, RUST, bold=True)
    for i, r in enumerate(rows[:30]):
        x = 45 + i * 17.7
        if i in (0, 5, 10, 15, 20, 25, 29):
            p.text(x + 7, 62, i, 16, SOFT, font=MONO)
        p.rect(x, 71, 13, 28, TEAL if i == 0 else MINT, TEAL, 2, 1)
        if i == 5 or r["decodes"] == 2:
            p.rect(x, 113, 13, 28, RUST if i == 5 else ROSE, RUST, 2, 1)
    p.path("M140 148 V161 H58", RUST)
    p.text(48, 185, "5  B reads", 18, RUST, "start", bold=True)
    p.text(562, 185, "6 to 28  Both decode", 18, RUST, "end", bold=True)
    p.label(24, 231, "ZOOM OUT  /  ALL 256 STEPS")
    p.rect(24, 248, 552, 24, MINT, TEAL, 3)
    p.rect(24 + 552 * 5 / 256, 248, 552 * 24 / 256, 24, RUST, RUST, 2)
    p.text(24, 301, "24 with B", 17, RUST, "start", bold=True)
    p.text(576, 301, "227 more for A alone", 18, TEAL, "end", bold=True)
    p.write(out, "engine-steps")


def pack(out):
    p = Plate(
        342,
        "Two sequences in a single work plan",
        "In the simplified Metal packing plan for step five, one position belongs to A and twenty belong to B. Boundaries at 0, 1, and 21 separate each sequence. Past keys and values are addressed by sequence.",
    )
    p.label(23, 30, "STEP 5  /  RECONSTRUCTED MODEL INPUT")
    p.text(44, 73, "A", 21, TEAL, bold=True)
    p.text(320, 73, "B has 20 fresh prompt positions", 19, RUST, bold=True)
    for i in range(21):
        x = 32 + i * 25.6
        p.rect(x, 87, 22, 37, MINT if not i else ROSE, TEAL if not i else RUST, 3)
    for x, value in [(31, 0), (56, 1), (568, 21)]:
        p.path(f"M{x} 129 v10", INK)
        p.text(x, 160, value, 17, INK, font=MONO)
    p.text(300, 159, "Boundaries in the packed input", 17, SOFT)
    p.path("M26 180 H574", RULE)
    p.node(24, 201, 256, 65, "A’s history", "A’s block references", MINT, TEAL)
    p.node(320, 201, 256, 65, "B’s history", "B’s block references", ROSE, RUST)
    for x, c, n in [(152, TEAL, "A’s token 6"), (448, RUST, "B’s token 1")]:
        p.down(x, 269, 292, c)
        p.text(x, 321, n, 20, c, bold=True)
    p.write(out, "engine-pack")


def slots(out):
    p = Plate(
        382,
        "Same two questions, different finish order",
        "In trial one B waited over seven seconds for first text with one slot and 130 milliseconds with four. Both measurements share the same scale. Dashes span the wait for text, colored bars span delivery.",
    )
    p.label(24, 31, "CPU  /  TRIAL ONE  /  SECONDS FROM START")

    def x(t):
        return 56 + t * 0.059

    for i in range(0, 9, 2):
        xx = x(1000 * i)
        p.path(f"M{xx} 74 V319", RULE, 1, "3 6")
        p.text(xx, 63, i, 17, SOFT)
    for y, n in ((80, 1), (211, 4)):
        a, b = read(EX, f"slots-{n}")["trials"][0]["client_ms"]
        lag = (b["first_text"] - b["sent"]) / 1000
        p.text(
            67,
            y + 20,
            f"{n} slot" + ("s" if n > 1 else ""),
            20,
            INK,
            "start",
            bold=True,
        )
        p.text(548, y + 20, f"B waits {lag:.3f} s", 19, RUST, "end", bold=True)
        for d, c, r in [(a, TEAL, y + 49), (b, RUST, y + 88)]:
            start, first, end = map(x, (d["sent"], d["first_text"], d["finished"]))
            p.text(25, r + 6, d["name"], 19, c, bold=True)
            p.path(f"M{start} {r} H{first}", c, 3, "4 6")
            p.circle(start, r, 4, PAPER, c)
            p.rect(first, r - 8, end - first, 16, c, c, 3)
    p.path("M36 351 H84", SOFT, 3, "4 6")
    p.text(96, 357, "Waiting for text", 18, SOFT, "start")
    p.rect(310, 343, 44, 16, INK, INK, 3)
    p.text(368, 357, "Receiving the reply", 18, INK, "start")
    p.write(out, "engine-slots")


def throughput(out):
    rows = read(DATA, "concurrency")["measured"]
    p = Plate(
        347,
        "The two clocks move differently",
        "Eight requests of 64 generated tokens finish as a group in less time with more simultaneous clients. The median individual request takes longer. Each panel has its own scale.",
    )
    p.label(24, 30, "METAL  /  EIGHT REPLIES OF 64 TOKENS")
    for y, key, scale, c, title in [
        (70, "wall_s", 1.5, TEAL, "Wall time for all eight replies"),
        (221, "e2e_median_s", 0.25, RUST, "Median time for one complete reply"),
    ]:
        p.text(24, y, title, 21, INK, "start", bold=True)
        for i, r in enumerate(rows):
            base = y + 30 + 35 * i
            n = r["concurrency"]
            p.text(
                24, base + 6, f"{n} user" + ("s" if n != 1 else ""), 17, SOFT, "start"
            )
            p.rect(104, base - 8, 354, 16, GOLD, GOLD, 2)
            p.rect(104, base - 8, 354 * r[key] / scale, 16, c, c, 2)
            p.text(574, base + 6, f"{r[key] * 1000:,.1f} ms", 18, c, "end", bold=True)
    p.write(out, "engine-clocks")


def waits(out):
    p = Plate(
        418,
        "Where the first reader waited",
        "Eight sequential 64-token replies. The first took 88 ms to show text. All eight took about 156 ms from first text to completion.",
    )
    rows = read(EX, "concurrency-clients")["measured-c1"]
    p.label(23, 35, "REPLY")
    for x, label, color in ((118, "Until first text", RUST), (326, "Rest of reply", TEAL)):
        p.rect(x, 20, 22, 16, color, "none", 2)
        p.text(x + 32, 35, label, 18, color, "start")

    def x(ms):
        return round(84 + ms * 1.91, 2)

    for t in range(0, 251, 50):
        p.path(f"M{x(t)} 55 V335", RULE, 1)
        p.text(x(t), 360, t, 16, SOFT, font=MONO)
    for row in rows:
        i = row["index"]
        y = 72 + 35 * i
        change = x(1000 * row["ttfc_s"])
        finish = x(1000 * row["e2e_s"])
        p.text(54, y + 6, i + 1, 17, INK, "end", MONO)
        p.rect(x(0), y - 10, round(change - x(0), 2), 20, RUST, "none", 0)
        p.rect(change, y - 10, round(finish - change, 2), 20, TEAL, "none", 0)
        if i == 0:
            p.text((x(0) + change) / 2, y + 6, "88 ms", 16, PAPER, bold=True)
    p.text(317, 395, "Milliseconds from sending each request", 18, SOFT)
    p.write(out, "engine-waits")


def chunks(out):
    p = Plate(
        391,
        "How to fit a 1,400-token prompt",
        "One position for A is reserved in each mixed step. With 512 positions available B uses 511, 511 and 378. With 1,024 it uses 1,023 and 377. Bar lengths represent positions, not time.",
    )
    p.label(24, 32, "CPU  /  SAME PROMPT  /  TWO STEP BUDGETS")
    for y, budget in [(70, 512), (249, 1024)]:
        rows = read(DATA, f"cpu-{budget}")["trials"][0]["chunks"]
        p.text(24, y, f"{budget:,} positions per step", 21, INK, "start", bold=True)
        for j, r in enumerate(rows):
            yy = y + 33 + 41 * j
            p.text(24, yy + 6, f"Step {j + 1}", 17, SOFT, "start")
            p.rect(97, yy - 14, 56, 28, MINT, TEAL, 4)
            p.text(125, yy + 6, "A  1", 17, TEAL, bold=True)
            p.text(170, yy + 6, "+", 19, SOFT)
            p.rect(187, yy - 14, 384 * (budget - 1) / 1023, 28, PAPER, RULE, 3)
            width = 384 * r["prompt_positions"] / 1023
            p.rect(187, yy - 14, width, 28, ROSE, RUST, 3)
            p.text(
                187 + width / 2,
                yy + 6,
                f"B  {r['prompt_positions']:,}",
                18,
                RUST,
                bold=True,
            )
    p.text(
        24,
        367,
        "The outlined space is unused. A’s single position is enlarged.",
        17,
        SOFT,
        "start",
    )
    p.write(out, "engine-chunks")


def gaps(out):
    p = Plate(
        333,
        "Which reader noticed the budget change?",
        "Three measurements for each budget. Across budgets the longest gaps in stream A are separated by about a second. B’s first-text ranges overlap.",
    )
    p.label(24, 31, "CPU  /  SECONDS  /  THREE RUNS PER SETTING")

    def x(t):
        return 110 + t * 0.113

    for i in range(5):
        xx = x(1000 * i)
        p.path(f"M{xx} 68 V307", RULE, 1.2, "4 6")
        p.text(xx, 58, i, 16, SOFT)
    for y, key, c, title in [
        (97, "a_longest_gap_ms", TEAL, "A’s longest pause"),
        (225, "b_first_text_ms", RUST, "B’s wait for first text"),
    ]:
        p.text(24, y, title, 21, c, "start", bold=True)
        for j, budget in enumerate((512, 1024)):
            yy = y + 31 + 44 * j
            times = sorted(row[key] for row in read(DATA, f"cpu-{budget}")["trials"])
            p.text(24, yy + 6, f"{budget:,}", 18, SOFT, "start")
            p.path(f"M110 {yy + 16} H562", RULE, 1)
            p.path(f"M{x(min(times))} {yy} H{x(max(times))}", c, 2)
            for k, t in enumerate(times):
                p.circle(x(t), yy + (k - 1) * 10, 4, c)
            xx = x(median(times))
            p.text(
                xx - 20 if j or key.startswith("b") else xx + 20,
                yy + 6,
                f"{median(times) / 1000:.3f} s",
                17,
                c,
                "end" if j or key.startswith("b") else "start",
                bold=True,
            )
    p.write(out, "engine-gaps")


def cancel(out):
    r = read(EX, "cancel-streams")
    samples = r["disconnect"]["samples"]
    p = Plate(
        331,
        "The client leaves and the counters settle",
        "The full run took 1,024 iterations. The disconnected run had stopped at 36 by the first sample. At each of three checks the running and waiting queues were empty and the active KV gauge was back at zero.",
    )
    p.label(24, 31, "METAL  /  ENGINE ITERATIONS")
    for y, label, n, c in [
        (77, "Full reply", r["control"]["samples"][-1]["iterations"], TEAL),
        (123, "Cut short", samples[0]["iterations"], RUST),
    ]:
        p.text(24, y + 6, label, 18, INK, "start")
        p.rect(126, y - 9, 361, 18, GOLD, GOLD, 2)
        p.rect(126, y - 9, n * 361 / 1024, 18, c, c, 2)
        p.text(569, y + 6, f"{n:,}", 20, c, "end", bold=True)
    p.path("M24 160 H576", RULE)
    p.label(24, 191, "THREE CHECKS AFTER CLOSING THE STREAM")
    for i, sample in enumerate(samples):
        center = 113 + i * 187
        p.rect(center - 87, 208, 174, 96, MINT, TEAL)
        p.text(center, 237, f"{sample['elapsed_s']:.4f} s", 19, TEAL, bold=True)
        p.text(center, 263, f"{sample['iterations']} steps", 18, INK)
        p.text(center, 287, "0% active KV", 17, SOFT)
    p.write(out, "engine-cancel")


def shared(out):
    p = Plate(
        333,
        "The first twenty-four positions match",
        "The Qwen requests share the chat template. On the CPU the first 32-position blocks differ. Repeating B gives a complete matching block and leaves four fresh positions.",
    )
    p.label(22, 32, "CPU  /  REUSE ON  /  ONE CELL PER INPUT ID")
    rows = read(EX, "positions")[1]["rows"]
    assert [r["usage"]["prompt_tokens_details"]["cached_tokens"] for r in rows] == [
        0,
        0,
        32,
    ]
    p.text(104, 72, "Same 24 IDs", 18, SOFT, "start", bold=True)
    p.path("M99 90 v-8 h297 v8", SOFT)
    for i, (name, r) in enumerate(zip(["A", "B", "B again"], rows)):
        y = 102 + i * 49
        p.text(18, y + 21, name, 17, INK, "start", bold=True)
        for j in range(len(r["ids"])):
            c = TEAL if i == 2 and j < 32 else SOFT if j < 24 else RUST
            bg = TEAL if i == 2 and j < 32 else GOLD if j < 24 else ROSE
            p.rect(99 + j * 12.5, y, 9.5, 28, bg, c, 1, 1)
    p.path("M497 58 V239", INK, 1.6, "4 4")
    p.text(497, 51, "32", 17, INK, bold=True)
    p.path("M101 239 v10 h393 v-10", TEAL)
    p.text(295, 274, "32 reused", 19, TEAL, bold=True)
    p.text(521, 274, "4 new", 18, RUST, bold=True)
    p.text(300, 312, "The first B fills a block. The second B can read it.", 18, INK)
    p.write(out, "engine-prefix")


def draw_engine_figures(out):
    for draw in (
        invitation,
        processes,
        steps,
        pack,
        slots,
        throughput,
        waits,
        chunks,
        gaps,
        cancel,
        shared,
    ):
        draw(out)


if __name__ == "__main__":
    draw_engine_figures(Path("art"))
