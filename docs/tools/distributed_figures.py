"""Chapter 8. Draw the two tutors and their logs, from one question to 170."""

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

DATA = Path("lab/inference-results/phase08")


def data(name):
    return json.loads((DATA / f"{name}.json").read_text())


def tutors(folder):
    p = Plate(
        304,
        "Two copies of a tutor",
        "Each tutor can answer independently. A has a prefix cached but a queue of work. B is idle but has never read X.",
    )
    p.label(27, 32, "A NEW QUESTION ABOUT CHAPTER X")
    p.letter(277, 52)
    p.path("M301 85 v14 H159 v15 M301 99 H441 v15", INK)
    for x, name, queue, book in [(28, "A", 2, True), (310, "B", 0, False)]:
        p.node(x, 115, 262, 65, "Replica " + name, "same weights")
        p.label(x + 12, 218, "Prefix X")
        p.label(x + 12, 267, "Waiting")
        for j in range(2):
            left = x + 112 + j * 64
            p.rect(left, 194, 58, 34, MINT if book else PAPER, TEAL if book else RULE)
            p.text(
                left + 29,
                217,
                f"X{j + 1}" if book else "-",
                18,
                TEAL if book else SOFT,
                bold=True,
            )
            if j < queue:
                p.letter(left + 5, 242, RUST, ROSE)
        if not queue:
            p.text(x + 171, 267, "empty", 19, SOFT)
    p.write(folder, "dist-tutors")

    rows = data("replicas")
    p = Plate(
        317,
        "Two ways to divide ten requests",
        "Each server handles five requests under either rule. Alternation gets one complete hit. Affinity gets eight.",
    )
    p.label(25, 36, "BOOK")
    for i, r in enumerate(rows["roundrobin"]["rows"]):
        p.text(154 + i * 44, 37, r["group"], 21, INK, font=MONO, bold=True)
    for j, (policy, title) in enumerate(
        [("roundrobin", "Alternate"), ("affinity", "Affinity")]
    ):
        y = 64 + j * 96
        p.text(24, y + 24, title, 20, INK, "start", bold=True)
        p.text(24, y + 62, "Reused", 17, SOFT, "start")
        for i, r in enumerate(rows[policy]["rows"]):
            m = 154 + i * 44
            p.text(m, y + 24, r["pod_header"], 20, INK, font=MONO)
            hit = r["hits"]
            p.rect(
                m - 18, y + 38, 36, 33, MINT if hit else PAPER, TEAL if hit else RULE, 4
            )
            p.text(m, y + 61, hit, 18, TEAL if hit else SOFT, font=MONO, bold=bool(hit))
        if not j:
            p.rule(y + 85)
    p.rect(31, 265, 23, 23, MINT, TEAL, 3)
    p.text(65, 283, "Both blocks hit", 17, TEAL, "start")
    p.text(562, 283, "17 queried per call", 17, SOFT, "end")
    p.write(folder, "dist-ledger")

    p = Plate(
        305,
        "A changed second block",
        "X and Z share the first eight tokens. A miss in the second block still leaves an eight-token hit.",
    )
    p.label(32, 35, "ONE REPLICA     /     TWO SLOTS")
    for i, (name, who, other) in enumerate(
        [("Cached X", "X", "X"), ("Visit Z", "X", "Z"), ("Repeat Z", "X", "Z")]
    ):
        y = 61 + i * 70
        p.text(32, y + 30, name, 19, INK, "start", bold=True)
        for j, key in enumerate([who, other]):
            hit = i == 2 or (i == 1 and j == 0)
            x = 151 + j * 154
            p.rect(x, y, 148, 46, MINT if hit else PAPER, TEAL if hit else SOFT, 4)
            p.text(
                x + 74,
                y + 30,
                f"{key}{j * 8} ... {key}{j * 8 + 7}",
                18,
                TEAL if hit else INK,
                font=MONO,
                bold=hit,
            )
        p.text(
            565,
            y + 30,
            ["in use", "8 hits", "16 hits"][i],
            18,
            SOFT if not i else TEAL,
            "end",
        )
    p.text(300, 282, "A fresh seventeenth token follows each pair.", 18, SOFT)
    p.write(folder, "dist-partial")


def path_and_memory(folder):
    p = Plate(
        348,
        "The Envoy route to B",
        "A client enters through port 18899. Envoy asks the picker on port 9002, then makes its own connection to B on port 18002.",
    )
    p.label(28, 31, "ISOLATED LOOPBACK NETWORK")
    p.node(28, 130, 114, 66, "Client", "HTTP")
    p.arrow(149, 163, 192)
    p.node(200, 130, 168, 66, "Envoy", ":18899", MINT, TEAL)
    p.node(200, 48, 168, 55, "Picker", ":9002", GOLD, INK)
    p.path("M252 125 V108 m-5 8 l5 -8 l5 8", INK, 2)
    p.down(316, 108, 125)
    p.text(181, 87, "Ask via gRPC", 17, SOFT, "end")
    p.text(387, 86, "Choose B", 17, SOFT, "start")
    p.node(419, 130, 152, 66, "Replica A", ":18001", PAPER, SOFT)
    p.node(419, 235, 152, 66, "Replica B", ":18002", MINT, TEAL)
    p.path("M284 201 V268 H364", TEAL, 3)
    p.arrow(360, 268, 410, TEAL)
    p.text(267, 242, "Send the question", 18, TEAL, "end")
    p.text(267, 270, "to the chosen address", 18, TEAL, "end")
    p.text(29, 324, "The reply travels back through Envoy.", 18, SOFT, "start")
    p.write(folder, "dist-path")

    d = data("live-prefix")
    p = Plate(
        373,
        "What the picker missed",
        "On the third request a different prefix goes straight to B. The picker sees the chapter return on call four. B reports zero hits on call four and 128 on call five.",
    )
    p.label(26, 33, "CALL")
    p.label(86, 33, "INPUT")
    p.label(236, 33, "ENTRY", SOFT, "end")
    p.label(282, 33, "B SCORE")
    p.label(407, 33, "HITS AT B")
    for i, r in enumerate(d["runs"]):
        y = 50 + i * 51
        k = r["chosen"]
        assert k == "b"
        delta = r["after"][k]["hits"] - r["before"][k].get("hits", 0)
        proxies = [a for a in d["proxy"] if a["request_id"] == r["id"]]
        if i == 2:
            p.rect(16, y, 568, 44, GOLD, GOLD)
        p.tag(44, y + 21, i + 1, RUST if i == 2 else INK)
        p.text(76, y + 28, r["prompt"], 18, INK, "start")
        p.text(
            236,
            y + 28,
            "Envoy" if proxies else "Direct",
            18,
            RUST if not proxies else SOFT,
            "end",
        )
        p.text(
            315,
            y + 28,
            proxies[0]["scores"][d["addresses"][k]] if proxies else "-",
            20,
            INK if proxies else RUST,
            font=MONO,
            bold=True,
        )
        p.rect(
            389, y + 9, 120, 25, MINT if delta else PAPER, TEAL if delta else RULE, 3
        )
        if not delta:
            p.path(f"M389 {y + 9} v25", RUST, 3)
        p.text(565, y + 28, delta, 20, TEAL if delta else RUST, "end", MONO, True)
    p.rule(310)
    p.text(
        30, 339, "Call 3 bypassed Envoy. Calls 4 and 5 got the same", 18, INK, "start"
    )
    p.text(30, 362, "score for B and different amounts of reuse.", 18, INK, "start")
    p.write(folder, "dist-memory")

    p = Plate(
        269,
        "One ID, three witnesses",
        "For e0f33dbd the picker scored B highest. The Envoy target matched its upstream. The simulator received 129 tokens without a hit.",
    )
    r = d["runs"][3]
    t = next(e for e in d["proxy"] if e["request_id"] == r["id"])
    p.label(26, 32, "ONE REQUEST")
    p.text(567, 33, r["id"][:8], 19, TEAL, "end", MONO, True)
    p.path("M47 77 V214", TEAL)
    for i, (name, line) in enumerate(
        [
            ("Picker", "A scores 0, B scores 1"),
            ("Envoy", t["upstream"] + " matches target"),
            ("B", "129 tokens queried, zero hits"),
        ]
    ):
        y = 77 + i * 68
        p.tag(47, y, str(i + 1), TEAL)
        p.text(85, y + 7, name, 21, INK, "start", bold=True)
        p.text(201, y + 7, line, 18, INK, "start")
        if i < 2:
            p.path(f"M85 {y + 32} H564", RULE, 1)
    p.write(folder, "dist-join")


def scores(folder):
    d = data("live-membership")
    p = Plate(
        304,
        "The idle replica is still running",
        "The backlog on A stays the same. Removing B from discovery makes A the only candidate and the reply takes over two seconds.",
    )
    p.label(28, 32, "LIST")
    p.label(99, 32, "SENT TO")
    p.label(218, 32, "FULL REPLY")
    for i, r in enumerate(d["runs"]):
        y = 57 + 59 * i
        dest = r["probe"]["backend"].upper()
        ms = r["probe"]["elapsed_ms"]
        col = TEAL if dest == "B" else RUST
        p.text(28, y + 23, " ".join(r["members"]).upper(), 20, INK, "start", MONO)
        p.tag(136, y + 16, dest, col)
        p.rect(218, y + 3, ms / 10, 26, col, col, 2)
        p.text(566, y + 23, f"{ms:,.2f} ms", 18, col, "end")
    p.rule(231)
    p.text(
        29, 258, "While B was absent from the list, a direct call", 18, SOFT, "start"
    )
    p.text(29, 283, "to B succeeded in 659.98 ms.", 18, SOFT, "start")
    p.write(folder, "dist-membership")

    p = Plate(
        355,
        "An endpoint that changes the winner",
        "A gets half a point for a prefix. B always totals one. A's queue score rises when a very busy C enters the comparison.",
    )
    p.label(26, 32, "REPLICA C")
    p.label(175, 32, "A'S TWO SCORES")
    p.label(566, 32, "LEADER", SOFT, "end")
    p.path("M406 47 V268", RUST, 2, "4 4")
    rows = json.loads(Path("examples/distributed/scored.json").read_text())
    for i, trial in enumerate(rows):
        y = 58 + 53 * i
        items = trial[0]
        label = ["absent", "2 waiting", "4 waiting", "unknown"][i]
        p.text(27, y + 22, label, 19, INK, "start")
        x = 146
        for key, col, fill in [("PrefixScore", TEAL, MINT), ("QueueScore", INK, GOLD)]:
            val = items[key]
            if val:
                p.rect(x, y, 260 * val, 33, fill, col, 0)
                p.text(
                    x + 130 * val, y + 23, f"{val:.2f}", 18, col, font=MONO, bold=True
                )
                x += 260 * val
        p.text(539, y + 23, ["B", "tie", "A", "B"][i], 20, INK, bold=True)
    p.text(407, 285, "B = 1.00", 17, RUST, font=MONO, bold=True)
    for i, (f, c, t) in enumerate([(MINT, TEAL, "A prefix"), (GOLD, INK, "A queue")]):
        p.rect(42 + i * 167, 308, 24, 20, f, c, 1)
        p.text(77 + i * 167, 325, t, 18, c, "start")
    p.text(566, 325, "Equal weights", 17, SOFT, "end")
    p.write(folder, "dist-third")

    p = Plate(
        316,
        "Wait or start again?",
        "In separate trials, choosing busy A placed the probe behind two requests. B could answer immediately after its one synthetic service delay.",
    )
    p.label(26, 32, "ONE SLOT PER SERVER     /     400 ms SERVICE")
    d = data("scored-route")
    for i, (key, who) in enumerate([("prefix", "A"), ("queue", "B")]):
        y = 59 + i * 113
        ms = median(
            t["dispatch_through_echo_ms"] for t in d["trials"] if t["selected"] == who
        )
        p.text(28, y + 14, f"Choose {who}", 19, INK, "start", bold=True)
        p.text(568, y + 14, f"{ms:,.2f} ms median", 18, INK, "end")
        for j, label in enumerate(
            ["Active", "Waiting", "Probe"] if not i else ["Probe"]
        ):
            x = 30 + j * 181
            c, f = (TEAL, MINT) if label == "Probe" else (SOFT, PAPER)
            p.rect(x, y + 32, 175, 44, f, c)
            p.text(x + 87.5, y + 61, label, 19, c, bold=True)
    p.text(
        30,
        294,
        "Service order shown. The active call had already begun.",
        17,
        SOFT,
        "start",
    )
    p.write(folder, "dist-queue")


def discovery(folder):
    p = Plate(
        305,
        "Two good Pods, no destinations",
        "When the selector matches the labels, the Service has two destinations. The broken selector matches neither Pod.",
    )
    for i, (title, color) in enumerate([("MATCH", TEAL), ("NO MATCH", RUST)]):
        y = 151 * i
        p.label(27, y + 32, title, color)
        p.node(26, y + 56, 138, 68, "Service", ":80")
        p.text(281, y + 62, "Selector", 17, SOFT)
        p.arrow(174, y + 79, 384 if not i else 278, color)
        p.text(281, y + 112, "2 ready" if not i else "0 ready", 18, color, bold=True)
        for j in range(2):
            p.rect(408, y + 19 + 60 * j, 162, 44, PAPER, INK)
            p.text(489, y + 48 + 60 * j, f"Pod {j + 1}   :8080", 18, INK)
        if i:
            p.path(f"M303 {y + 69} l20 20 m0 -20 l-20 20", RUST, 4)
        else:
            p.path("M390 79 V41 H405 M390 79 V101 H405", TEAL)
            p.rule(148)
    p.write(folder, "dist-selector")

    p = Plate(
        314,
        "When the second Pod started answering",
        "All ten immediate requests reached A. After five seconds the next ten reached A six times and B four times.",
    )
    d = data("kind-2")
    a = d["solo"][0]["pod"]
    for i, (title, key) in enumerate(
        [("IMMEDIATE", "pair"), ("AFTER FIVE SECONDS", "settled")]
    ):
        y = i * 112
        p.label(24, 34 + y, title)
        for j, r in enumerate(d[key]):
            left = 25 + 55 * j
            dest = "A" if r["pod"] == a else "B"
            col = TEAL if dest == "B" else SOFT
            p.rect(left, y + 51, 47, 45, MINT if dest == "B" else PAPER, col)
            p.text(left + 23.5, y + 81, dest, 21, col, bold=True)
    p.path("M102 214 V239 H128", TEAL)
    p.text(137, 246, "First call to B warms its own two blocks.", 18, TEAL, "start")
    p.text(29, 289, "Next three visits to B add 48 hits.", 19, INK, "start", bold=True)
    p.write(folder, "dist-traffic")

    p = Plate(
        367,
        "Two separate routes to the same Pods",
        "One Kubernetes Service carries questions. Another discovers servers for measurement. Disabling the second leaves the first intact.",
    )
    p.label(26, 32, "SERVE A REQUEST", TEAL)
    p.node(26, 59, 137, 73, "Clients", "six loops")
    p.node(213, 59, 156, 73, "Service", "replica", MINT, TEAL)
    p.arrow(171, 95, 205, TEAL)
    p.arrow(377, 95, 426, TEAL)
    p.node(433, 59, 141, 73, "Pods", "A and B", MINT, TEAL)
    p.label(26, 180, "MEASURE DEMAND", RUST)
    p.node(430, 204, 146, 68, "Discovery", "queue-source", ROSE, RUST)
    p.node(217, 204, 146, 68, "Adapter", "active + waiting")
    p.node(24, 204, 144, 68, "HPA", "target 2 each")
    p.down(503, 140, 197, RUST)
    p.arrow(422, 238, 371, RUST, True)
    p.arrow(210, 238, 175, INK)
    p.down(96, 279, 316, INK)
    p.text(113, 308, "Set the desired replica count", 18, SOFT, "start")
    p.text(29, 345, "Deployment", 21, INK, "start", bold=True)
    p.arrow(165, 338, 264, INK)
    p.text(281, 345, "Create or retire Pods", 19, INK, "start")
    p.write(folder, "dist-scale")

    d = data("autoscale")
    intro = min(
        r["receive_s"] for r in d["clients"] if r["pod"] != d["initial"][0]["pod"]
    )
    p = Plate(
        334,
        "The first answer from the new Pod",
        "Four calls around the first additional reply. One finishes before it. Two touch the boundary. A call starting strictly later enters the after window.",
    )
    p.label(26, 32, "CLIENT CLOCK     /     SECONDS")

    def x(t):
        return round(132 + (t - 14.3) * 80, 2)

    for i, (identifier, group) in enumerate(
        [("c3r7", "Before"), ("c1r8", "Across"), ("c1r9", "Across"), ("c0r8", "After")]
    ):
        r = next(k for k in d["clients"] if k["id"] == identifier)
        y = 93 + i * 49
        col = TEAL if group != "Across" else RUST
        p.text(27, y + 6, identifier, 19, INK, "start", MONO, True)
        p.text(564, y + 6, group, 18, col, "end")
        p.path(f"M{x(r['send_s'])} {y} H{x(r['receive_s'])}", col, 6)
        p.circle(x(r["send_s"]), y, 5, PAPER, col)
        p.circle(x(r["receive_s"]), y, 6, col)
    p.text(x(intro) + 15, 99, "17.183", 16, TEAL, "start", MONO)
    p.path(f"M{x(intro)} 64 V266", RUST, 2, "4 4")
    p.text(x(intro), 56, f"{intro} s", 18, RUST, font=MONO, bold=True)
    p.circle(34, 297, 5, PAPER, INK)
    p.text(51, 304, "sent", 17, SOFT, "start")
    p.circle(132, 297, 6, INK)
    p.text(148, 304, "reply", 17, SOFT, "start")
    p.text(566, 304, "4 of 170 calls shown", 17, SOFT, "end")
    p.write(folder, "dist-cut")

    p = Plate(
        349,
        "No reading and zero are different",
        "The traffic endpoints remain available through a long gap in the external queue metric. Once zero is observed the replica count returns to one.",
    )
    m = d["milestones"]

    def time_x(t):
        return round(140 + 425 * (t - m["burst"]) / 76, 2)

    x0 = time_x(m["metric_unavailable"])
    x1 = time_x(m["metric_restored"])
    p.rect(x0, 55, x1 - x0, 193, GOLD, GOLD, 0)
    p.label((x0 + x1) / 2, 37, "NO EXTERNAL READING", RUST, "middle")
    for y, k, txt, high in [
        (113, "external_metric", "Demand", 6),
        (224, "ready", "Ready", 2),
    ]:
        p.text(27, y - 16, txt, 19, INK, "start", bold=True)
        for n in (0, high):
            yy = y - n * 49 / high
            p.text(128, yy + 6, n, 16, SOFT, "end", MONO)
            p.path(f"M140 {yy} H566", RULE, 1)
        prev = None
        for r in d["timeline"]:
            n = r[k]
            if n is None:
                prev = None
                continue
            xx = time_x(r["s"])
            yy = y - n * 49 / high
            if prev:
                p.path(f"M{prev[0]} {prev[1]} H{xx} V{yy}", TEAL, 1.5)
            p.circle(xx, yy, 3, TEAL)
            prev = (xx, yy)
    p.path("M140 262 H565", SOFT, 1)
    for n in [0, 20, 40, 60, 75]:
        xx = time_x(n + m["burst"])
        p.path(f"M{xx} 262 v5", SOFT, 1)
        p.text(xx, 286, n, 16, SOFT, font=MONO)
    p.text(347, 321, "Driver seconds after launch", 18, INK)
    p.write(folder, "dist-silence")


def proof(folder):
    p = Plate(
        446,
        "Two observed request paths and one connection still to test",
        "A changing file supplied the picker. Separately, an in-cluster "
        "client reached a Kubernetes Service and both Pods. Linking cluster "
        "membership to a picker decision still needs a separate experiment.",
    )
    rows = (
        ("OBSERVED  /  FILE DISCOVERY", ("Address file", "AB, A, AB"),
         ("Picker", "two reloads"), ("Replies", "B, A, B")),
        ("OBSERVED  /  KUBERNETES SERVICE", ("Two bursts", "10 calls each"),
         ("Service", "port 8000"), ("Responders", "1 Pod, then 2")),
        ("OPEN TEST  /  FOLLOW ONE REQUEST ID", ("InferencePool", "Pod selector"),
         ("Picker", "candidates?"), ("Pod reply", "which copy?")),
    )
    for i, (title, *steps) in enumerate(rows):
        y = 30 + 139 * i
        color, fill = (RUST, ROSE) if i == 2 else (TEAL, MINT)
        p.label(20, y, title, color)
        for j, (name, detail) in enumerate(steps):
            x = 20 + 200 * j
            p.node(x, y + 17, 160, 68, name, detail, fill, color)
            if j < 2:
                p.arrow(x + 165, y + 51, x + 194, color, dashed=i == 2)
        if i < 2:
            p.rule(y + 106)
    p.text(300, 427, "Can the picker follow a change in cluster membership?", 18, SOFT)
    p.write(folder, "dist-proof")


def admission(folder):
    # Published stage means from the vLLM-Router AgentX Full replay.
    # https://vllm.ai/blog/2026-12-28-vllm-router-agent-aware-scheduling
    # The authors summed unrounded estimates on slightly different populations.
    previous, gate, engine, combined = 19.58, 5.63, 8.52, 14.14
    p = Plate(
        328,
        "Where did eleven seconds go?",
        "The new engine queue is shorter, but requests also wait at the gateway. "
        "Each bar shows mean time spent waiting, excluding model execution.",
    )
    p.label(24, 33, "AGENTX FULL")
    p.label(576, 33, "MEAN QUEUE TIME", SOFT, "end")
    p.rule(49)
    x, scale = 24, 28
    end = x + previous * scale
    join = x + gate * scale
    finish = x + combined * scale
    p.label(x, 79, "vLLM-Router 0.1.15")
    p.rect(x, 91, end - x, 56, MINT, TEAL)
    p.text((x + end) / 2, 126, f"Engine   {previous:.2f} s", 21, INK, bold=True)
    p.path(f"M{end} 147 V247", SOFT, 1.5, "4 5")
    p.label(x, 179, "EXPERIMENTAL BUILD")
    p.rect(x, 191, join - x, 56, ROSE, RUST)
    p.rect(join, 191, finish - join, 56, MINT, TEAL)
    p.text((x + join) / 2, 214, "Gateway", 17, RUST, bold=True)
    p.text((x + join) / 2, 236, f"{gate:.2f} s", 18, INK)
    p.text((join + finish) / 2, 226, f"Engine   {engine:.2f} s", 20, INK, bold=True)
    p.text((finish + end) / 2, 214, "Reduction", 17, SOFT)
    p.text((finish + end) / 2, 236, f"≈ {previous - combined:.2f} s", 19, INK)
    p.path(f"M{x} 256 v8 H{finish} v-8", INK, 1.5)
    p.text((x + finish) / 2, 294, f"Combined estimate   {combined:.2f} s", 20, INK, bold=True)
    p.write(folder, "dist-admission")


def draw_distributed_figures(folder):
    admission(folder)
    proof(folder)
    tutors(folder)
    path_and_memory(folder)
    scores(folder)
    discovery(folder)


if __name__ == "__main__":
    draw_distributed_figures(Path("art"))
