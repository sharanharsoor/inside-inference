"""Replay Chapter 9 with the Python 3.9+ standard library. No sockets or models."""

import argparse
import json
import re
import shlex
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "lab/inference-results/phase09"
EXTRA = ROOT / "examples/capstone"
ROUTE = "local-default"
MODEL = "local-engine-lab"
ALIASED = "lab-engine"
A, B = "127.0.0.2:18001", "127.0.0.3:18002"
REPLICAS = {A: "A", B: "B"}
TOKENS, DONE = "generation_tokens_total", "request_success_total"
RUNNING, WAITING = "num_requests_running", "num_requests_waiting"
RELEASE = "6573123715e214a9eaa3ad23372ee5157411e519"
LATER = "5b37ea275876c0e27333bca54d1b773b740d9937"


class EvidenceError(ValueError):
    pass


def check(ok, context):
    if not ok:
        raise EvidenceError(context)


def read(name, directory=DATA):
    return json.loads((directory / f"{name}.json").read_text(encoding="utf-8"))


def three():
    """Read the separate responses without pairing by an invented request ID."""
    rows = read("original-incompatible")
    check(len(rows) == 3, "missing prompts")
    print("Direct   Chat   Health   Direct text")
    for row in rows:
        d, c, h = (row[key] for key in ("direct", "routed", "management"))
        check(d["model"] == ALIASED and d["answer"], "direct answer")
        check(c["error"] == "api_error" and c["answer"] is None, "chat error")
        check(h["health"] == "healthy", "management reply")
        print(f"{d['status']:>6} {c['status']:>6} {h['status']:>8}   {d['answer']}")
    d, c = rows[0]["direct"], rows[0]["routed"]
    usage = d["usage"]
    print(
        f"First direct   {usage['prompt_tokens']} in + "
        f"{usage['completion_tokens']} out = {usage['total_tokens']} tokens"
    )
    print("First routed   x-vsr-response-path =", c["headers"]["x-vsr-response-path"])


def boundary():
    """Pair the original router events by request, independent of customer text."""
    groups = defaultdict(list)
    for event in read("incompatible-events"):
        groups[event["request_id"]].append(event)
    check(len(groups) == 3, "missing or duplicate IDs")
    for uid, rows in groups.items():
        check(
            [r["event"] for r in rows]
            == ["routing_decision", "neutral_response_decode_failed"],
            "unexpected router events",
        )
        choice, error = rows
        check(choice["selected_model"] == MODEL and choice["decision"] == ROUTE, uid)
        check(
            error["cause"]
            == 'field "choices": element 0: unknown field "weight_versions"',
            uid,
        )
    first = next(iter(groups))
    choice, error = groups[first]
    print("Router request", first)
    print(choice["event"], choice["decision"], choice["selected_model"])
    print(error["event"])
    print(error["cause"])
    print(f"{len(groups)} separate router IDs have this event pair.")


def switch():
    """Compare independent ordered summaries. The exported trace omits the IDs."""
    trace = read("trace")
    timeline = []
    print("Engine setup      direct  chat  health  routed text")
    for run, name in [
        ("original-incompatible", "original"),
        ("healthy", "adapter"),
        ("down", "stopped"),
        ("no-adapter", "control off"),
        ("restored", "control on"),
    ]:
        rows = read(run)
        for row in rows:
            d, c, h = (row[key] for key in ("direct", "routed", "management"))
            check(h["status"] == 200 and h["health"] == "healthy", "health")
            timeline.append(c["status"])
            if c["status"] == 200:
                check(d["answer"] == c["answer"] and c["answer"], "answer change")
                check(c["headers"]["x-vsr-selected-model"] == MODEL, "model")
                check(c["headers"]["x-vsr-selected-decision"] == ROUTE, "decision")
            if d["status"] is None:
                check(
                    d["error"] == "ConnectionRefusedError", "unexpected transport error"
                )
            if row == rows[0]:
                print(
                    f"{name:<16} {d['status'] or 'refused'!s:>7} {c['status']:>5}"
                    f" {h['status']:>7}  {c['answer'] or '-'}"
                )
    check(timeline == [r["code"] for r in trace], "trace status ordering")
    for r in trace:
        decision, *others = r["events"]
        check(
            r["local_destination"]
            and decision["event"] == "routing_decision"
            and decision["selected_model"] == MODEL
            and decision["decision"] == ROUTE,
            "unexpected route",
        )
        check(
            [e["event"] for e in others]
            == (["neutral_response_decode_failed"] if r["code"] == 502 else []),
            "unexplained failure",
        )
    print("All routed statuses in order", *timeline)
    print(
        len(trace), "model decisions,", timeline.count(502), "response decode failures"
    )


def unique(events, uid):
    found = [e for e in events if e["request_id"] == uid]
    check(len(found) == 1, f"{len(found)} matching pool records")
    return found[0]


def gateway(line, router, pool, code):
    # Parse the quoted fields from the archived Envoy format, not nearby timestamps.
    parts = shlex.split(line)
    check(parts[1] == "POST /v1/chat/completions HTTP/1.1", "unexpected route")
    check(parts[-3] == router["request_id"] == pool["request_id"], "different IDs")
    check(parts[-2] == "host.docker.internal:18010", "front destination")
    check(pool["status"] == int(parts[2]) == code, "response status")
    check(
        (router["original_model"], router["decision"], router["selected_model"])
        == ("auto", ROUTE, MODEL),
        "policy",
    )


def joined(row, pool_records):
    answer, trace = row["answer"], row["trace"]
    check(answer["id"].startswith("chatcmpl-"), "completion ID")
    uid = answer["id"].removeprefix("chatcmpl-")
    pool = unique(pool_records, uid)
    gateway(trace["front"], trace["router"], pool, 200)
    check(pool == trace["picker"], "wrong row")
    check(
        answer["decision"] == ROUTE
        and answer["alias"] == MODEL
        and answer["model"] == ALIASED
        and answer["path"] == "upstream",
        "aliases",
    )
    check(
        pool["upstream"] in REPLICAS and pool["target"] == pool["upstream"],
        "target and upstream disagree",
    )
    return pool["upstream"]


def loaded():
    rows = read("pool-real")["runs"]
    pool = [r["trace"]["picker"] for r in rows]
    row = rows[1]
    check(row["load"] == "a" and joined(row, pool) == B, "first loaded trial")
    return row


def route():
    row = loaded()
    ans, trace = row["answer"], row["trace"]
    pick, router = trace["picker"], trace["router"]
    print("Completion   ", ans["id"])
    print("Front proxy  ", shlex.split(trace["front"])[-3])
    print("Model policy ", router["request_id"])
    print("Pool proxy   ", pick["request_id"])
    print(router["original_model"], "->", ans["alias"], "->", ans["model"])
    print("Scores        A", pick["scores"][A], " B", pick["scores"][B])
    print("Target       ", pick["target"])
    print("Upstream     ", pick["upstream"])
    print("Client       ", pick["status"], ans["answer"], f"{ans['ms']:.3f} ms")


def delta(row, addr, key, left="before", right="after"):
    values = [row[k][addr][key] for k in ("before", "queued", "after_answer", "after")]
    check(all(0 <= v == int(v) for v in values), "counter values")
    check(values == sorted(values), "counter moved backwards")
    return int(row[right][addr][key] - row[left][addr][key])


def counters():
    row = loaded()
    print("                    A                  B")
    print("snapshot       run wait ok tok    run wait ok tok")
    for snapshot in ("before", "queued", "after_answer", "after"):
        parts = []
        for addr in REPLICAS:
            r = row[snapshot][addr]
            parts.append(
                f"{r[RUNNING]:3.0f} {r[WAITING]:4.0f} {r[DONE]:2.0f} {r[TOKENS]:3.0f}"
            )
        print(f"{snapshot:<15}" + "    ".join(parts))
    a, b = (delta(row, addr, TOKENS, "queued", "after_answer") for addr in REPLICAS)
    print(f"During chat    A +{a} tokens, B +{b} tokens")
    for addr, label in REPLICAS.items():
        print(
            f"Whole trial    {label} +{delta(row, addr, TOKENS)} tokens,"
            f" +{delta(row, addr, DONE)} successes"
        )


def joins():
    """Break copies of saved data. A bad join must fail even with matching text."""
    rows = read("pool-real")["runs"]
    row = rows[1]
    pool = [r["trace"]["picker"] for r in rows]
    # The fourth and second answers have the same text, queue scores and endpoint.
    check(
        rows[3]["answer"]["answer"] == row["answer"]["answer"]
        and pool[3]["upstream"] == pool[1]["upstream"],
        "look-alike control",
    )
    print("Original trial       accepted", REPLICAS[joined(row, pool)])
    wrong = deepcopy(row)
    wrong["trace"]["picker"]["upstream"] = A
    reset = deepcopy(row)
    reset["after_answer"][B][TOKENS] = 0
    for label, exercise in [
        ("Other B row only", lambda: joined(row, [pool[3]])),
        ("Duplicate row", lambda: joined(row, pool + [pool[1]])),
        ("Upstream changed", lambda: joined(wrong, [wrong["trace"]["picker"]])),
        ("Counter reset", lambda: delta(reset, B, TOKENS)),
    ]:
        try:
            exercise()
        except EvidenceError as err:
            print(f"{label:<20} rejected  {err}")
        else:
            raise EvidenceError(f"missed a broken control: {label}")


def repeat():
    seen = set()
    loaded_count = 0
    print("trial  busy  first  repeat     first ms  repeat ms")
    records = [read(key)["runs"] for key in ("pool-real", "pool-repeat")]
    for rows in records:
        check(
            [r["load"] for r in rows] == [None, "a", "b", "a", "b", None], "trial order"
        )
        pool = [r["trace"]["picker"] for r in rows]
        for r in rows:
            addr = joined(r, pool)
            busy = (r["load"] or "-").upper()
            a = r["answer"]
            check(
                a["id"] not in seen and a["answer"] == "Blue.",
                "duplicate or unexpected chat",
            )
            seen.add(a["id"])
            check(a["usage"]["completion_tokens"] == 3, "foreground length")
            check(len(r["background"]) == (0 if busy == "-" else 2), "background count")
            check(
                all(
                    b["usage"]["completion_tokens"] == 96 and b["code"] == 200
                    for b in r["background"]
                ),
                "background length or status",
            )
            if busy != "-":
                check(REPLICAS[addr] != busy, "busy replica answered")
                loaded_count += 1
            for endpoint, label in REPLICAS.items():
                load, foreground = int(label == busy), int(endpoint == addr)
                for snap in ("before", "queued", "after_answer", "after"):
                    expected = load if snap in ("queued", "after_answer") else 0
                    m = r[snap][endpoint]
                    check(m[RUNNING] == m[WAITING] == expected, "queue window")
                check(r["trace"]["picker"]["scores"][endpoint] == 1 - load, "score")
                check(
                    delta(r, endpoint, DONE)
                    == r["completed"][endpoint]
                    == 2 * load + foreground,
                    "completion accounting",
                )
                check(
                    delta(r, endpoint, TOKENS) == 192 * load + 3 * foreground,
                    "output length",
                )
                check(
                    delta(r, endpoint, DONE, "queued", "after_answer") == foreground,
                    "unexpected success during chat",
                )
        check(
            all(
                prev["after"] == rows[i]["before"]
                for i, prev in enumerate(rows[:-1], 1)
            ),
            "activity between trials",
        )
    for i, (left, right) in enumerate(zip(*records), start=1):
        x, y = [REPLICAS[r["trace"]["picker"]["upstream"]] for r in (left, right)]
        print(
            f"{i:>5}  {(left['load'] or '-').upper():>4}  {x:>5}  {y:>6}"
            f"  {left['answer']['ms']:>11.3f}  {right['answer']['ms']:>9.3f}"
        )
    for label, rows in zip(("first", "repeat"), records):
        n, t = [
            sum(delta(r, ep, metric) for r in rows for ep in REPLICAS)
            for metric in (DONE, TOKENS)
        ]
        print(f"{label:<6} {n} successes, {t} generated tokens")
    print(loaded_count, "loaded trials reached the idle replica.")


def fault():
    print("run      stage            health  chat  upstream  successes")
    seen = set()
    for name, label in (("picker-fault", "first"), ("picker-repeat", "repeat")):
        rows = read(name)
        check(
            [r["stage"] for r in rows] == ["baseline", "picker stopped", "recovered"],
            "missing fault stage",
        )
        for r in rows:
            pool = r["pool"]
            gateway(r["gateway"], r["router"], pool, r["status"])
            check(pool["request_id"] not in seen, "duplicate fault ID")
            seen.add(pool["request_id"])
            check(r["router_health"] == 200, "management endpoint")
            if r["stage"] == "picker stopped":
                check(
                    all(pool[k] is None for k in ("scores", "target", "upstream"))
                    and r["received"] == ""
                    and r["status"] == 500
                    and r["completed"] == 0,
                    "outage",
                )
            else:
                check(
                    pool["upstream"] == pool["target"] in REPLICAS
                    and r["received"] == "Blue."
                    and r["status"] == 200
                    and r["completed"] == 1,
                    "healthy control",
                )
            print(
                f"{label:<8} {r['stage']:<15} {r['router_health']:>7}"
                f" {r['status']:>5} {REPLICAS.get(pool['upstream'], '-'):>9} {r['completed']:>10.0f}"
            )


def classify(trial, key):
    if not trial["ok"]:
        check(trial["error"].startswith("invalid_upstream_json:"), "unexpected error")
        return "reject"
    body = trial[key]
    choice = body["choices"][0]
    check(
        choice["message"]["content"] == "Blue."
        and choice["finish_reason"] == "stop"
        and body["usage"]
        == {"prompt_tokens": 36, "completion_tokens": 3, "total_tokens": 39},
        "changed public result",
    )
    check("weight_versions" not in choice, "weight spans present")
    if choice.get("example_unknown_probe") is True:
        return "unknown"
    if choice["message"].get("extra_content") == {"lab": True}:
        return "nested"
    return "plain"


def codec():
    results = [read("codec-" + stem) for stem in ("release", "target-main")]
    check([r["commit"] for r in results] == [RELEASE, LATER], "wrong source revisions")
    check(all(len(r["cases"]) == 6 for r in results), "missing codec cases")
    print("case                          release  later")
    for old, new in zip(*(r["cases"] for r in results)):
        check(
            old["case"] == new["case"] and old["input"] == new["input"],
            "different fixtures",
        )
        print(
            f"{old['case']:<29} {classify(old, 'result'):<8} {classify(new, 'result')}"
        )


def fields():
    record = read("fields", EXTRA)
    check(record["commit"] == LATER, "wrong policy revision")
    check(len(record["cases"]) == 7, "incomplete policy matrix")
    print("input       default  no source  strict   dropped at default")
    for r in record["cases"]:
        a, b, c = [
            classify(r[policy], "body") for policy in ("default", "no_source", "strict")
        ]
        dropped = [
            d["Field"]
            for d in r["default"]["diagnostics"] or []
            if d["Action"] == "dropped"
        ]
        print(f"{r['case']:<11} {a:<8} {b:<10} {c:<8} {len(dropped)}")
        if r["case"] == "both":
            check(
                set(dropped)
                == {"choices[].example_unknown_probe", "choices.weight_versions"}
                and (a, b, c) == ("unknown", "plain", "reject"),
                "mixed output and diagnostics",
            )
    print("Both fields, default policy")
    for d in next(r for r in record["cases"] if r["case"] == "both")["default"][
        "diagnostics"
    ]:
        print(" ", d["Action"], d["Field"])


def fixtures():
    suites = ["TestVLLMRepliesDecode", "TestVLLMStreamsTranslateToEveryClient"]
    latest = ["TestVLLMServingMetadataDiagnostics", "TestVLLMOmniNonTextChunkIsRefused"]
    tests = []
    for path in (DATA / "provider-tests.txt", EXTRA / "provider-repeat.txt"):
        log = path.read_text(encoding="utf-8")
        check("\nPASS\n" in log and "FAIL" not in log, "test result")
        passed = re.findall(r"^\s*--- PASS: (\S+) ", log, re.MULTILINE)
        tests.append(set(passed))
        counts = Counter(name.split("/")[0] for name in passed if "/" in name)
        check(all(s in passed and counts[s] == 11 for s in suites), "fixture count")
        print(
            f"{path.name:<21} {counts[suites[0]]} replies  {counts[suites[1]]} streams"
        )
    check(
        tests[0] < tests[1] and tests[1] - tests[0] == set(latest), "additional cases"
    )
    for test in latest:
        print("PASS", test)


def usage():
    """Compare the common decoder and Looper on identical event bytes."""
    lines = (EXTRA / "usage/stream.txt").read_text(encoding="utf-8").splitlines()
    # None means the reader found no count. A zero is an observed count.
    cases = {
        "single-line": (20, 20, True),
        "multiline": (20, None, False),
        "CR-only": (20, None, False),
        "stale-before-multiline": (20, 15, True),
        "no-usage": (None, None, False),
        "reported-zero": (0, 0, False),
    }
    check(len(lines) == len(cases), "missing stream fixture")
    print("event                    decoder   Looper   complete")
    for line, (name, expected) in zip(lines, cases.items()):
        key, _, record = line.partition(": ")
        check(key == name and record.startswith(
            "decode_error=<nil> finalize_error=<nil> completed=true "
        ), f"{name} did not reach completion")
        # The two probes express absence differently.
        fields = dict(re.findall(r"(\w+)[=:](-?\d+|true|false)\b", record))
        decoded = int(fields["neutral_total"])
        decoded = None if decoded == -1 else decoded
        counted = None if fields["Unreported"] == "true" else int(fields["TotalTokens"])
        complete = fields["complete"] == "true"
        check((decoded, counted, complete) == expected, f"changed accounting in {name}")
        d = "absent" if decoded is None else str(decoded)
        c = "absent" if counted is None else str(counted)
        print(f"{name:<24} {d:>7}   {c:>6}   {'yes' if complete else 'no'}")


def endings():
    """Read the five different cuts recorded by the Python SSE decoder."""
    from stream_endings import replay

    replay()


def totals():
    """Identify the stage of rejection in the stored Go probe output."""
    log = (EXTRA / "usage/totals.txt").read_text(encoding="utf-8").splitlines()
    cases = [
        ("consistent", "14 + 11", "25", True),
        ("inconsistent_over", "14 + 11", "182", False),
        ("undercount", "14 + 11", "24", False),
        ("usage_absent", "absent", "absent", True),
        ("total_missing", "14 + 11", "absent", False),
        ("reasoning_in_completion", "14 + 168", "182", True),
    ]
    check(len(log) == 2 * len(cases) + 2, "incomplete totals log")
    error = "usage_total_mismatch: upstream usage totals are inconsistent"
    print("input + output    total   raw   buffered   stream")
    for name, addends, total, passes in cases:
        expected = "<nil>" if passes else error
        check(
            f"{name} raw_codec=<nil> direct_validation={expected} "
            f"engine={expected} translate={expected}" in log,
            "unexpected buffered result for " + name,
        )
        check(f"{name} stream={expected}" in log, "unexpected stream result for " + name)
        status = "pass" if passes else "reject"
        print(f"{addends:<15} {total:>7}   pass  {status:<10} {status}")
    check("reasoning_only_validation=" + error in log, "reasoning-only change")
    check("reconciled_validation=<nil>" in log, "reconciled usage")
    print("Add estimated reasoning alone     reject")
    print("Also derive the output total      pass")


def check_mixed(row):
    """Assert actual field membership, even for a false or null value."""
    wanted = {"choices[].example_unknown_probe", "choices.weight_versions"}
    check(row["case"] == "both", "wrong fixture")
    for policy, outcome in (("default", "unknown"), ("no_source", "plain"), ("strict", "reject")):
        result = row[policy]
        check(classify(result, "body") == outcome, policy + " result")
        if result["ok"]:
            member = "example_unknown_probe" in result["body"]["choices"][0]
            check(member == (policy == "default"), policy + " marker presence")
    dropped = [d["Field"] for d in row["default"]["diagnostics"] if d["Action"] == "dropped"]
    check(len(dropped) == 2 and set(dropped) == wanted, "default diagnostics")


def contract():
    """Try three deliberate mistakes in memory, without editing the captured replies."""
    record = read("fields", EXTRA)
    check(record["commit"] == LATER, "wrong policy revision")
    rows = {r["case"]: r for r in record["cases"]}
    for key, outcome in (("plain", "plain"), ("malformed", "reject")):
        for policy in ("default", "no_source", "strict"):
            check(classify(rows[key][policy], "body") == outcome, key + " control")
    row = rows["both"]
    check_mixed(row)
    print("Recorded controls and mixed field case   pass")
    for label, policy, key, value in [
        ("Return the version field as null", "default", "weight_versions", None),
        ("Leave a false marker in the rewrite", "no_source", "example_unknown_probe", False),
        ("Change the answer by one character", "default", "message", {"role": "assistant", "content": "Blue"}),
    ]:
        copy = deepcopy(row)
        copy[policy]["body"]["choices"][0][key] = value
        try:
            check_mixed(copy)
        except EvidenceError:
            print(f"{label:<40} caught")
        else:
            raise EvidenceError("Missed deliberate change: " + label)
    check_mixed(row)


def main():
    views = (
        three,
        boundary,
        switch,
        route,
        counters,
        joins,
        repeat,
        fault,
        codec,
        fields,
        fixtures,
        usage,
        endings,
        totals,
        contract,
    )
    commands = {view.__name__: view for view in views}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("view", choices=[*commands, "all"])
    name = parser.parse_args().view
    selected = views if name == "all" else [commands[name]]
    for i, view in enumerate(selected):
        if i:
            print()
        view()


if __name__ == "__main__":
    main()
