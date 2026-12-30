"""Explore the saved Chapter 2 evidence offline."""

import argparse
import json
from pathlib import Path
from textwrap import fill

RESULTS = Path(__file__).resolve().parents[1] / "lab/inference-results/phase02"


def read(name):
    return json.loads((RESULTS / (name + ".json")).read_text(encoding="utf-8"))


def check(condition, message):
    if not condition:
        raise SystemExit(f"Evidence check failed. {message}")


def invoices():
    """Compare cache hits with the invoice ledger."""
    print("Invoice ledger | phase02/bill*.json")
    ledger = read("billoff17")["ledger"]
    print("   ".join(f"Invoice {q.split()[-1][:-1]} = {v}" for q, v in ledger.items()))
    print("Cache     Invoice order  Returned totals          Visits  Hits  Right")
    for mode, file in [
        ("Off", "billoff17"),
        ("Exact", "billexact17"),
        ("Semantic", "billsemantic17"),
        ("Semantic", "billsemantic18"),
    ]:
        run = read(file)
        check(run["ledger"] == ledger, "The invoice ledger changed between runs.")
        rows = run["rows"]
        visits = []
        hits = []
        for row in rows:
            question = f"What is the total on invoice number {row['invoice']}?"
            expected = ledger[question]
            correct = row["actual"] == expected
            check(
                expected == row["expected"] and correct == row["correct"],
                "The recorded verdict disagrees with the ledger.",
            )
            if row["source"] == "cache":
                check(row["calls"] == 0, "A cache hit reached the ledger.")
                hits.append(correct)
            else:
                check(
                    row["source"] == "upstream" and row["calls"] == 1,
                    "Expected one visit per upstream request.",
                )
                visits.append(question)
        check(visits == run["received_by_backend"], "The ledger log differs.")
        order = " ".join(str(row["invoice"]) for row in rows)
        totals = " ".join(row["actual"] for row in rows)
        print(
            f"{mode:<10}{order:<15}{totals:<25}{len(visits):>5}"
            f"{len(hits):>6}{sum(hits):>7}"
        )
    print("\nVisits count backend calls. Right counts correct cache hits.")


def cache_run(name):
    """Align each serial request with one usage event in the saved order."""
    run = read(name + "-full")
    lines = (RESULTS / (name + "-events.jsonl")).read_text().splitlines()
    events = [json.loads(line) for line in lines]
    usage = [i for i, e in enumerate(events) if e["event"] == "llm_usage"]
    rows = run["trials"]
    check(len(usage) == len(rows), "Usage events and requests differ in count.")
    check(
        sum(row["calls"] for row in rows) == run["fixture_count"],
        "The fixture count disagrees with the calls.",
    )
    thresholds = {event["threshold"] for event in events if "threshold" in event}
    check(len(thresholds) == 1, "Expected one threshold per run.")
    cutoff = thresholds.pop()
    scores = {}
    for row, index in zip(rows, usage):
        hit = row["response_path"] == "cache"
        check(
            row["status"] == 200
            and row["calls"] == int(not hit)
            and hit == events[index].get("from_cache", False),
            "The paths, usage events and backend calls disagree.",
        )
        if hit:
            # The memory cache emits an unlabelled score just before usage.
            score, used, detail = events[index - 1 : index + 2]
            check(
                score["event"] == detail["event"] == "cache_hit"
                and score["similarity"] >= cutoff
                and used["request_id"] == detail["request_id"]
                and row["route"] == detail["category"],
                "The cache events no longer align with the request sequence.",
            )
            scores[row["label"]] = score["similarity"]
    return cutoff, rows, scores


def similarity():
    """Compare two thresholds in longer cache runs."""
    print("Synthetic replies | phase02/*-full.json and *-events.jsonl")
    print("Cutoff  Request          Source     Calls  Reply  Similarity")
    examples = (
        "original", "paraphrase", "punctuation", "negated", "invoice17",
        "invoice18", "scope1", "scope2", "negation2",
    )
    prompts = None
    for name in ("semantic", "relaxed"):
        cutoff, rows, scores = cache_run(name)
        sequence = [(row["label"], row["payload"]) for row in rows]
        check(prompts is None or prompts == sequence, "The request sequences differ.")
        prompts = sequence
        for row in rows:
            label = row["label"]
            if label in examples:
                reply = row["reply"].split()[-1]
                print(
                    f"{cutoff:<8.2f}{label:<17}{row['response_path']:<11}"
                    f"{row['calls']:>4}   {reply:<7}{scores.get(label, '-')}"
                )
    print()
    for label, payload in prompts:
        if label in ("original", "paraphrase", "negated", "scope1", "scope2", "negation2"):
            print(f"{label.capitalize():<13}{payload['messages'][-1]['content']}")
    print("\nReply numbers identify synthetic answers within each run.")
    print("Scores are aligned by event order. A dash means no score was logged.")


# Port, served model name and display name for each logical tutor.
BACKENDS = {
    "qwen-tutor": (18010, "lab-engine", "Qwen"),
    "smol-tutor": (18011, "lab-smol", "SmolLM2"),
}


def gateway_rows():
    """Join by label. Only joined.json retains the router request ID."""
    routed = [r for r in read("routed")["rows"] if r["port"] == 9199]
    logs = read("joined")
    by_label = {log["label"]: log for log in logs}
    labels = {row["label"] for row in routed}
    check(
        len(logs) == len(routed) == len(labels) and set(by_label) == labels,
        "Each gateway call needs a unique matching log.",
    )
    for row in routed:
        log = by_label[row["label"]]
        headers = row["headers"]
        selected = headers["x-vsr-selected-model"]
        port, served, _ = BACKENDS[selected]
        check(
            log["model"] == selected
            and served == row["served"]
            and log["decision"] == headers.get("x-vsr-selected-decision", ""),
            "The selected decision or model differs across records.",
        )
        check(
            log["port"] == port
            and log["access"].endswith(f':{port}"')
            and f'"{log["request_id"]}"' in log["access"],
            "The Envoy access entry disagrees with the router record.",
        )
        expected = {model: int(model == served) for _, model, _ in BACKENDS.values()}
        check(
            row["backend_completion_delta"] == expected,
            "The vLLM completion counters disagree with the returned model.",
        )
        yield row, log


def tutors():
    """Compare gateway choices with the D3 replay."""
    d3 = {row["label"]: row for row in read("d3")["rows"]}
    print("Tutor requests | phase02/routed.json, joined.json and d3.json")
    print("Prompt        Intended  Live route  Backend    D3 offline")
    print("---------------------------------------------------------")
    actions = {
        "computer-science-route": "CS",
        "math-route": "math",
        "fallback-route": "fallback",
    }
    overrides = []
    graded = live_matches = d3_matches = 0
    for row, log in gateway_rows():
        label = row["label"]
        if row["requested"] != "auto":
            check(
                row["requested"] == log["model"]
                and log["reason"] == "model_specified"
                and not log["decision"],
                "The named tutor was not selected.",
            )
            overrides.append((row, log))
            continue
        trial = d3.pop(label)
        check(
            row["text"] == trial["text"] and row["expected"] == trial["expected"],
            "The D3 prompt or intended subject differs.",
        )
        intended = row["expected"]
        choice = trial["response"]["choice"]
        route = actions[log["decision"]]
        expected = "CS" if intended == "computer science" else intended or "mixed"
        if intended:
            graded += 1
            live_matches += route == ("fallback" if expected == "other" else expected)
            d3_matches += choice == intended
        tutor = BACKENDS[log["model"]][2]
        offline = "CS" if choice == "computer science" else choice
        print(f"{label:<14}{expected:<10}{route:<12}{tutor:<11}{offline}")
    check(not d3, "Some D3 rows have no gateway counterpart.")
    print("\nCS means computer science. Mixed prompts are ungraded.")
    print("For 'other' we expected the fallback route.")
    print(f"Labelled prompts | Live {live_matches}/{graded} | D3 {d3_matches}/{graded}")
    print("\nExplicit tutor requests, excluded from scoring")
    for row, log in overrides:
        print(f"  {row['requested']:<13} -> {row['served']:<12} on {log['port']}")


def trace():
    """Follow the contrast request to the backend."""
    calls = {row["label"]: (row, log) for row, log in gateway_rows()}
    row, log = calls["contrast"]
    print("Contrast request | phase02/routed.json and joined.json")
    print(fill(row["text"], width=70))
    print(f"\nIntended subject   {row['expected']}")
    print(f"Client requested   {row['requested']} on {row['port']}")
    print(f"Router decision    {log['decision']}")
    print(f"Route confidence   {row['headers']['x-vsr-selected-confidence']}")
    print(f"Selected tutor     {log['model']}")
    print(f"Envoy destination  port {log['port']}")
    print(f"Returned model     {row['served']}")
    for _, model, name in BACKENDS.values():
        delta = row["backend_completion_delta"][model]
        print(f"{name:<19}Completion counter change {delta:+g}")
    print(f"Answer             {row['answer']}")
    print("\nThe files match by prompt label. The log contains the request ID.")
    print(f"One backend counter rose for each of {len(calls)} gateway requests.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    for command in (invoices, similarity, tutors, trace):
        subparser = commands.add_parser(command.__name__, help=command.__doc__)
        subparser.set_defaults(run=command)
    parser.parse_args().run()
