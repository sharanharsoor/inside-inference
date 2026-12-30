"""Original diagrams for the return trip. Run from the book root."""

from pathlib import Path

from inspect_capstone import DONE, REPLICAS, TOKENS, A, B, loaded, read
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


def first(out):
    p = Plate(
        306,
        "One prompt. Three separate calls.",
        "The direct call gets Blue. The routed call gets 502. The router still answers healthy.",
    )
    p.label(30, 34, "THE FIRST THREE CALLS")
    for i, (heading, detail, result, code) in enumerate(
        [
            ("Ask the model", "POST to 18010", "Blue.", 200),
            ("Ask via Envoy", "POST to 9099", "No answer", 502),
            ("Check the router", "GET on 8280", "healthy", 200),
        ]
    ):
        y = 86 + i * 84
        c, f = (TEAL, MINT) if code == 200 else (RUST, ROSE)
        p.tag(48, y, i + 1)
        p.text(80, y - 3, heading, 20, INK, "start", bold=True)
        p.text(80, y + 21, detail, 17, SOFT, "start")
        p.arrow(275, y, 333, c)
        p.rect(344, y - 32, 222, 64, f, c)
        p.text(388, y + 7, code, 22, c, font=MONO, bold=True)
        p.path(f"M427 {y - 20} v40", c, 1)
        p.text(496, y + 7, result, 19, c)
    p.write(out, "end-answers")

    p = Plate(
        332,
        "Follow the name, then the address",
        "The client says auto, the router selects local-engine-lab and the vLLM API serves lab-engine using Qwen weights.",
    )
    p.label(30, 34, "ONE CHAT, THREE MODEL NAMES")
    for i, (who, name, why) in enumerate(
        [
            ("Client", "auto", "Leave the choice to policy"),
            ("Router", "local-engine-lab", "Pick a configured provider"),
            ("vLLM API", "lab-engine", "Ask the server for its alias"),
        ]
    ):
        y = 55 + i * 72
        p.text(32, y + 26, who, 19, INK, "start", bold=True)
        if i:
            p.down(174, y - 25, y - 3, TEAL)
        p.rect(138, y, 428, 44, MINT if i == 1 else PAPER, TEAL)
        p.text(160, y + 28, name, 20, TEAL, "start", MONO, True)
        p.text(427, y + 62, why, 17, SOFT)
    p.rect(32, 275, 534, 40, GOLD, GOLD)
    p.text(299, 302, "Loaded weights   ·   Qwen2.5-0.5B-Instruct", 19, INK, bold=True)
    p.write(out, "end-names")

    p = Plate(
        420,
        "The second conversation with the router",
        "Envoy takes the request to vLLM. A consultation on the return path ends in a 502 when the router reads a reply field.",
    )
    p.label(30, 34, "ONE ROUTED REQUEST   /   TIME GOES DOWN")
    for x, name in [(59, "Client"), (217, "Envoy"), (380, "Router"), (536, "vLLM")]:
        p.text(x, 77, name, 20, INK, bold=True)
        p.path(f"M{x} 91 V395", RULE, 2, "4 6")
    for i, (x, x2, name) in enumerate(
        [
            (59, 217, "Chat"),
            (217, 380, "Pick a model"),
            (380, 217, "Use the alias"),
            (217, 536, "Forward the question"),
            (536, 217, "Reply with choices"),
            (217, 380, "Read reply"),
            (380, 217, "Reject field"),
            (217, 59, "HTTP 502"),
        ]
    ):
        c = TEAL if i < 6 else RUST
        y = 120 + i * 39
        p.arrow(x, y, x2, c)
        p.text((x + x2) / 2, y - 9, name, 17, c, bold=i >= 6)
    p.write(out, "end-return")


def control(out):
    p = Plate(
        330,
        "The answer and the label beside it",
        "The message and weight_versions sit at the same level in the first choice. The examples change the version field only.",
    )
    p.label(30, 34, "INSIDE THE FIRST CHOICE")
    p.rect(30, 53, 540, 126, PAPER, INK)
    p.text(45, 81, "choices[0]", 19, INK, "start", MONO, True)
    p.path("M63 93 v61 h20 M63 113 h20", SOFT)
    p.text(95, 119, "message.content", 18, TEAL, "start", MONO, True)
    p.text(95, 160, "weight_versions", 18, RUST, "start", MONO, True)
    p.text(335, 119, "“Blue.”", 21, TEAL, "start", bold=True)
    p.text(335, 160, "null", 18, RUST, "start", MONO)
    p.label(30, 213, "VARY JUST THE LOWER LINE")
    for x, w, desc, topic in [
        (30, 151, "Absent", "No such key"),
        (193, 151, "Null", "Key present"),
        (356, 214, "Version spans", "Tokens 0, 1, 2 use v1"),
    ]:
        p.rect(x, 229, w, 78, GOLD, RULE)
        p.text(x + w / 2, 260, desc, 19, INK, bold=True)
        p.text(x + w / 2, 286, topic, 17, SOFT)
    p.write(out, "end-field")

    p = Plate(
        306,
        "Nine chats and nine green checks",
        "The management endpoint answered 200 at each stage. Four chats failed during decoding and one while the model was down.",
    )
    p.label(30, 32, "NINE CHATS, IN ORDER")
    for x, name, w in [
        (33, "Original", 154),
        (195, "Adapter", 154),
        (357, "Off", 46),
        (411, "Controls", 112),
    ]:
        p.path(f"M{x + 20} 88 h{w}", SOFT, 1.5)
        p.text(x + 20 + w / 2, 77, name, 17, SOFT)
    events = read("trace")
    for row, tag in [(0, "Chat"), (1, "Health")]:
        y = 135 + row * 86
        p.text(30, y - 15, tag, 17, INK, "start", bold=True)
        for i, e in enumerate(events):
            code = e["code"] if row == 0 else 200
            c, f = (TEAL, MINT) if code == 200 else (RUST, ROSE)
            x = 52 + i * 54
            p.rect(x, y, 47, 42, f, c, 4)
            p.text(x + 23.5, y + 27, code, 18, c, font=MONO, bold=True)
    p.text(300, 290, "Off = engine stopped. Controls = adapter off, then on.", 17, SOFT)
    p.write(out, "end-switch")


def replicas(out):
    p = Plate(
        502,
        "Two questions on the way to Qwen",
        "The first proxy asks Semantic Router which model. The pool proxy asks the Endpoint Picker which replica and sends the chat to B.",
    )
    p.label(30, 33, "THE POOL   /   A HAS A QUEUE")
    p.node(31, 55, 220, 56, "Client on host")
    p.down(143, 112, 151)
    p.text(166, 138, "9199", 17, INK, "start", MONO)
    p.node(31, 154, 220, 69, "Front Envoy", "Send to the pool", MINT, TEAL)
    p.node(357, 154, 213, 69, "Semantic Router", "Which model?", GOLD, INK)
    p.arrow(251, 172, 357, SOFT, True)
    p.arrow(357, 205, 251, SOFT, True)
    p.text(304, 194, "50051", 16, SOFT, font=MONO)
    p.down(143, 224, 300, TEAL)
    p.text(166, 253, "18010 on host", 17, SOFT, "start")
    p.rect(15, 267, 570, 221, "none", RULE, 9, 1.5)
    p.text(166, 289, "18899 inside the shared network namespace", 17, SOFT, "start")
    p.node(31, 303, 220, 68, "Pool Envoy", "Forward to B", MINT, TEAL)
    p.node(357, 303, 213, 68, "Endpoint Picker", "Which replica?", GOLD, INK)
    p.arrow(251, 319, 357, SOFT, True)
    p.arrow(357, 355, 251, SOFT, True)
    p.text(304, 343, "9002", 16, SOFT, font=MONO)
    p.down(143, 372, 406, TEAL)
    p.node(31, 409, 220, 66, "B  ·  18002", "One chat", MINT, TEAL)
    p.node(357, 409, 213, 66, "A  ·  18001", "Two direct jobs", ROSE, RUST)
    p.text(304, 444, "Qwen", 17, SOFT)
    p.write(out, "end-pool")

    p = Plate(
        346,
        "Which server finished a request?",
        "In the snapshots around the chat, A generated eight tokens and B three. Only B completed a request.",
    )
    p.label(30, 32, "THREE INTERVALS   /   TOKENS GENERATED")
    row = loaded()
    times = ["before", "queued", "after_answer", "after"]
    for x, name in zip((98, 232, 366, 500), ("Start", "Queue", "Reply", "Drained")):
        p.text(x, 81, name, 18, INK, bold=True)
        p.path(f"M{x} 94 V298", RULE, 1.6, "5 5")
    p.rect(208, 94, 182, 204, GOLD, GOLD)
    for i, (ep, c) in enumerate([(A, RUST), (B, TEAL)]):
        y = 134 + i * 107
        p.text(37, y + 8, REPLICAS[ep], 23, c, bold=True)
        for j, k in enumerate(times):
            x = 98 + j * 134
            total = int(row[k][ep][TOKENS])
            p.circle(x, y, 25, PAPER, c)
            p.text(x, y + 7, total, 19, c, bold=True)
            if j:
                diff = total - int(row[times[j - 1]][ep][TOKENS])
                p.arrow(x - 107, y, x - 28, c)
                p.text(x - 67, y - 10, "+" + str(diff), 17, c, bold=True)
                delta = int(row[k][ep][DONE] - row[times[j - 1]][ep][DONE])
                if delta:
                    p.text(x - 67, y + 42, f"{delta} finished", 17, c, bold=True)
    p.text(300, 327, "Read each circle as a counter since startup.", 18, SOFT)
    p.write(out, "end-window")

    p = Plate(
        332,
        "Same answer, same replica, different calls",
        "The second and fourth calls both returned Blue from B. The completion ID distinguishes them.",
    )
    p.label(30, 34, "TWO ANSWERS THAT LOOK ALIKE")
    rows = read("pool-real")["runs"]
    for y, i, c, f in [(53, 1, TEAL, MINT), (183, 3, RUST, ROSE)]:
        row = rows[i]
        ans = row["answer"]
        pick = row["trace"]["picker"]
        ident = ans["id"].split("-")[1]
        p.rect(30, y, 540, 108, f, c)
        p.text(49, y + 30, f"Call {i + 1}", 19, c, "start", bold=True)
        p.text(173, y + 30, ans["answer"], 19, c, bold=True)
        p.text(307, y + 30, "Scores 0 / 1", 18, c)
        p.text(501, y + 30, "B", 19, c, bold=True)
        p.text(50, y + 64, f"chatcmpl-{ident}…", 17, INK, "start", MONO)
        p.arrow(251, y + 58, 326, c)
        p.text(351, y + 64, pick["request_id"][:8] + "…", 17, INK, "start", MONO)
        p.text(50, y + 92, "Client", 16, SOFT, "start")
        p.text(351, y + 92, "Proxy log", 16, SOFT, "start")
    p.text(300, 318, "Shortened for the drawing. Compare every character.", 17, SOFT)
    p.write(out, "end-join")

    p = Plate(
        289,
        "Which replica served each chat?",
        "Eight busy trials went to the idle endpoint. The final equal-score choice changed on a fresh run.",
    )
    p.label(30, 33, "SIX CALLS, THEN A FRESH START")
    rows, again = [read(name)["runs"] for name in ["pool-real", "pool-repeat"]]
    for i, h in enumerate(["Call", "Busy", "First", "Repeat"]):
        y = 75 + i * 49
        p.text(33, y + 6, h, 18, INK, "start", bold=i >= 2)
        for j, (r, s) in enumerate(zip(rows, again)):
            load = (r["load"] or "-").upper()
            val = (
                str(j + 1),
                load,
                REPLICAS[r["trace"]["picker"]["upstream"]],
                REPLICAS[s["trace"]["picker"]["upstream"]],
            )[i]
            x = 166 + j * 74
            c, f = (
                (INK, PAPER)
                if i == 0
                else (RUST, ROSE)
                if i == 1
                else (TEAL, MINT)
                if load != "-"
                else (INK, GOLD)
            )
            if i:
                p.rect(x - 29, y - 20, 58, 40, f, RULE, 4)
            p.text(x, y + 6, val, 19, c, bold=True)
    p.text(300, 275, "The first and last columns have two top scores.", 17, SOFT)
    p.write(out, "end-repeat")


def incident(out):
    p = Plate(
        352,
        "Locate the last successful step",
        "A policy decision appears in all three incidents. A missing picker, a rejected reply and a stopped model leave different evidence.",
    )
    p.label(30, 33, "THE LAST THING WE CAN VERIFY")
    for i, (code, action, where, result) in enumerate(
        [
            (500, "Model picked", "Missing picker", "No pool target"),
            (502, "Reply inspected", "Unknown field", "Reply refused"),
            (503, "Model picked", "Engine stopped", "Direct TCP refused"),
        ]
    ):
        y = 54 + i * 97
        p.rect(30, y, 75, 76, ROSE, RUST)
        p.text(67, y + 46, code, 23, RUST, bold=True)
        p.text(129, y + 28, action, 18, TEAL, "start", bold=True)
        p.path(f"M130 {y + 49} H302", TEAL, 3)
        p.path(f"M313 {y + 43} l12 12 M325 {y + 43} l-12 12", RUST, 3)
        p.text(348, y + 28, where, 18, INK, "start", bold=True)
        p.text(348, y + 56, result, 18, RUST, "start")
    p.write(out, "end-fault")

    p = Plate(
        322,
        "Take the network out",
        "The same fixed answers enter two revisions. The well-formed version label changes outcome. The malformed message fails both.",
    )
    p.label(30, 34, "TWO CHECKOUTS, THE SAME INPUT")
    p.node(160, 54, 280, 61, "One JSON fixture", "Chat in, Chat out", GOLD)
    p.path("M300 115 V140 H161 M300 140 H439", SOFT)
    for x, rev, field, c, f in [
        (161, "6573123", "Reject", RUST, ROSE),
        (439, "5b37ea2", "Omit field", TEAL, MINT),
    ]:
        p.down(x, 140, 162, SOFT)
        p.rect(x - 128, 165, 256, 138, PAPER, RULE)
        p.text(x, 193, rev, 19, INK, font=MONO, bold=True)
        for j, (what, result, col) in enumerate(
            [("Plain", "Accept", TEAL), ("Spans", field, c), ("Number", "Reject", RUST)]
        ):
            y = 220 + j * 32
            p.text(x - 110, y, what, 17, INK, "start")
            p.text(x + 108, y, result, 17, col, "end", bold=True)
    p.write(out, "end-fixtures")

    p = Plate(
        412,
        "Two representations of one reply",
        "Two fields are dropped from the normalized record. The source copy retains the unknown flag while filtering the known server field. A rebuilt reply has neither.",
    )
    p.label(30, 33, "THE MIXED FIXTURE")
    p.node(
        57,
        51,
        486,
        70,
        "Blue.  +  version spans  +  unknown flag",
        "One reply from the provider",
        GOLD,
    )
    p.path("M300 122 V139 H160 M300 139 H440", SOFT)
    for x, h, t, c, fill, choice, answer in [
        (160, "Neutral record", "Blue.", INK, PAPER, "Rebuild without source", "Blue."),
        (
            440,
            "Filtered source",
            "Blue. + unknown flag",
            TEAL,
            MINT,
            "Replay by default",
            "Blue. + unknown flag",
        ),
    ]:
        p.down(x, 139, 163, SOFT)
        p.node(x - 127, 166, 254, 76, h, t, fill, c)
        p.down(x, 243, 307, c)
        p.rect(x - 122, 258, 244, 29, PAPER, PAPER)
        p.text(x, 278, choice, 17, c, bold=True)
        p.node(x - 127, 310, 254, 68, "Client", answer, fill, c)
    p.text(300, 401, "Both paths omit the version spans.", 17, SOFT)
    p.write(out, "end-envelope")

    p = Plate(
        327,
        "A test that grows with the promise",
        "A health response verifies the router. A synthetic chat asks for text. A two-turn test asks the application to retrieve the right order and act on it.",
    )
    p.label(30, 33, "WHAT DID THE CUSTOMER NEED?")
    for i, (title, detail) in enumerate(
        [
            ("Is the router answering?", "GET its management health page."),
            ("Can a reply reach the application?", "POST a chat and read its content."),
            (
                "Can this customer resume the order?",
                "Check two turns with a test order.",
            ),
        ]
    ):
        y = 49 + i * 90
        x = 30 + i * 33
        p.rect(x, y, 566 - x, 76, MINT if i == 2 else PAPER, TEAL if i == 2 else RULE)
        p.tag(x + 29, y + 38, i + 1, TEAL if i == 2 else SOFT)
        p.text(x + 56, y + 30, title, 18, INK, "start", bold=True)
        p.text(x + 56, y + 57, detail, 17, SOFT, "start")
    p.write(out, "end-close")


def accounting(out):
    p = Plate(
        403,
        "Two lines, one event",
        "An earlier total of 15 survives in a line reader. A reader of the whole event gets the final 20.",
    )
    p.label(24, 32, "FIRST RECEIPT", SOFT)
    p.text(576, 32, "12 in  +  3 out  =  15", 19, INK, "end", MONO)
    p.path("M24 48H576", RULE)
    p.label(24, 80, "LAST RECEIPT", SOFT)
    p.text(576, 80, "12 in  +  8 out  =  20", 19, INK, "end", MONO)
    p.rect(24, 94, 552, 114, GOLD, RULE)
    for y, value in [(127, '{"usage":{"prompt_tokens":12,'), (158, '"completion_tokens":8,"total_tokens":20}}')]:
        p.text(43, y, "data:", 17, RUST, "start", MONO, True)
        p.text(104, y, value, 17, INK, "start", MONO)
    p.path("M44 186H300", SOFT, 1, "4 4")
    p.text(553, 191, "Blank line ends the event", 17, SOFT, "end")
    for x, tone, bg, heading, amount, note in [
        (157, TEAL, MINT, "Join the data fields", "20", "The new count replaces 15."),
        (443, RUST, ROSE, "Read each line alone", "15", "Neither half parses alone."),
    ]:
        p.down(x, 209, 243, tone)
        p.rect(x - 133, 250, 266, 129, bg, tone)
        p.text(x, 279, heading, 18, tone, bold=True)
        p.text(x, 329, amount, 40, tone, font=MONO, bold=True)
        p.text(x, 360, note, 17, INK)
    p.write(out, "end-event")

    p = Plate(
        375,
        "Two ways to report 182",
        "In one fixture 157 tokens have no explanation. A separate control explicitly includes 157 reasoning tokens in the 168 output tokens.",
    )
    p.label(24, 34, "FIRST FIXTURE", RUST)
    p.text(576, 34, "Reported total  182", 18, INK, "end")
    p.text(24, 70, "14 input  +  11 output  =  25", 20, INK, "start", MONO)
    for y, fill, color, wording in [
        (87, ROSE, RUST, "157 unexplained"),
        (253, MINT, TEAL, "157 reasoning tokens"),
    ]:
        p.rect(24, y, 42, 52, SOFT, PAPER, 2)
        p.rect(66, y, 34, 52, INK, PAPER, 2)
        p.rect(100, y, 476, 52, fill, color, 2)
        p.text(45, y + 33, "14", 17, PAPER, font=MONO)
        p.text(83, y + 33, "11", 17, PAPER, font=MONO)
        p.text(338, y + 33, wording, 19, color, bold=True)
    p.path("M24 166 H576", RULE)
    p.label(24, 199, "SEPARATE CONTROL", TEAL)
    p.text(576, 199, "Reported total  182", 18, INK, "end")
    p.text(24, 236, "14 input  +  168 output  =  182", 20, INK, "start", MONO)
    p.path("M67 314v10h508v-10 M321 324v8", TEAL)
    p.text(321, 355, "11 + 157 are already inside the 168", 18, TEAL, bold=True)
    p.write(out, "end-totals")


def draw_capstone_figures(folder):
    first(folder)
    control(folder)
    replicas(folder)
    incident(folder)
    accounting(folder)


if __name__ == "__main__":
    draw_capstone_figures(Path("art"))
