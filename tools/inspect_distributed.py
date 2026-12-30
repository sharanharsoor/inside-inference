"""Chapter 8. Join the saved measurements without contacting a cluster or model."""

import argparse
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "lab/inference-results/phase08"
LAB = ROOT / "lab/inference-learning-workbook/assets/phase-08"
EXAMPLES = ROOT / "examples/distributed"
sys.path.insert(0, str(LAB))

import check_epp  # noqa: E402
import check_scaling  # noqa: E402


def load(name, folder=DATA):
    return json.loads((folder / (name + ".json")).read_text(encoding="utf-8"))


def trials():
    return [load("replicas" + suffix) for suffix in ("", "-2", "-3")]


def reused(r):
    assert r["http"] == 200 and r["echo_matches"]
    assert r["after"]["queries"] - r["before"]["queries"] == r["prompt_tokens"] == 17
    delta = r["after"]["hits"] - r["before"]["hits"]
    assert delta == r["hits"]
    return delta


def placement():
    runs = trials()
    first = runs[0]
    for i, d in enumerate(runs):
        assert d["blocks_per_replica"] == 2 and d["tokens_per_block"] == 8
        for policy in ("roundrobin", "affinity"):
            record = d[policy]
            rows = record["rows"]
            topics = "".join(r["group"] for r in rows)
            assert topics == "XXYYXXYYXY"
            assert len({r["id"] for r in rows}) == 10
            servers = "".join(r["pod_header"] for r in rows)
            hits = [reused(r) for r in rows]
            queries = sum(r["prompt_tokens"] for r in rows)
            assert record["queried"] == queries and record["hits"] == sum(hits)
            assert Counter(servers) == {"A": 5, "B": 5}
            if i == 0:
                if policy == "roundrobin":
                    print("textbook      " + topics)
                print(
                    f"{policy:<14}{servers}   {sum(hits):3}/{queries}  {sum(hits) / queries:5.1%}"
                )
                print("prefix hit    " + "".join("+" if n else "." for n in hits))
            else:
                previous = first[policy]["rows"]
                for before, after in zip(previous, rows):
                    assert (before["pod_header"], before["hits"]) == (
                        after["pod_header"],
                        after["hits"],
                    )
    assert first["roundrobin"]["rows"][4]["predicted_hits"] == 16
    assert first["roundrobin"]["rows"][4]["hits"] == 0
    print("3 trials agree on all 20 destinations and hit counts.")


def eviction():
    for i, d in enumerate(trials()):
        r = d["recovery"]
        prefix = r["prefix"]
        assert "".join(t["group"] for t in prefix) == "XXZZYX"
        assert [reused(t) for t in prefix] == [0, 16, 8, 16, 0, 0]
        assert r["sleeping"] and r["ready_during_sleep"] == 200
        tests = [r["diverted"], r["awake"], r["survivor"], *r["replacement"]]
        assert all(t["group"] == "X" for t in tests)
        assert [reused(t) for t in tests] == [0, 0, 16, 0, 16]
        if not i:
            for label, seq in (("book", prefix), ("X on", tests)):
                print(
                    label
                    + "   "
                    + "".join(
                        f"{t['group' if seq is prefix else 'pod_header']:>4}"
                        for t in seq
                    )
                )
                print("hits   " + "".join(f"{reused(t):4}" for t in seq))
            print(
                f"Sleep flag {r['sleeping']}    /ready HTTP {r['ready_during_sleep']}"
            )


def prefix():
    d = load("live-prefix")
    assert d["simulated_cache"] == {"blocks": 2, "block_tokens": 64, "seed": 42}
    report = check_epp.check(d)
    events = report["observations"]
    assert [r["selected"] for r in events] == ["b"] * 5
    assert [r["hits"] for r in events] == [0, 128, 0, 0, 128]
    assert [r["queries"] for r in events] == [129] * 5
    assert [r["entry"] for r in events] == ["proxy", "proxy", "b", "proxy", "proxy"]
    print("call  via     input    score B  reply  queried  hits")
    for i, r in enumerate(report["observations"], 1):
        score = r["scores"]["b"] if r["scores"] else "-"
        via = "Envoy" if r["entry"] == "proxy" else "direct"
        print(
            f"{i:>3}   {via:<7} {r['prompt']:<8}{score:>4}      {r['selected'].upper()}   {r['queries']:>6}  {r['hits']:>4}"
        )
    print(
        f"{report['verified_replies']} verified replies, {report['proxy_access_lines']} proxy rows."
    )


def join():
    d = load("live-prefix")
    access, candidates = check_epp.routes(d)
    for r in d["runs"][3:]:
        uid = r["id"]
        hit = access[uid]
        pod = r["chosen"]
        before, after = (r[k][pod] for k in ("before", "after"))
        match = [e for e in candidates[uid] if e["Endpoint"]["Name"] == pod]
        assert len(match) == 1 and hit["upstream"] == d["addresses"][pod]
        assert r["echo"] and r["id_matches"] and r["http"] == int(hit["status"]) == 200
        print(
            f"{uid[:8]}   score {match[0]['Score']}   {hit['status']} from {pod.upper()}"
        )
        print(f"  target {hit['target']}    upstream {hit['upstream']}")
        for counter in ("queries", "hits"):
            a, b = before[counter], after[counter]
            print(f"  {counter:<7}  {b} - {a} = {b - a}")


def queue():
    # A control in the local simulator. These numbers are discussed in the text.
    runs = trials()
    for policy in ("blind", "load"):
        rows = [r[policy] for r in runs]
        for r in rows:
            assert r["configured_delay_ms"] == 300
            assert r["load"]["A"]["running"] == r["load"]["A"]["waiting"] == 1
            assert r["load"]["B"]["running"] == r["load"]["B"]["waiting"] == 0
            assert r["cost"] == {"A": 24 if policy == "load" else 0, "B": 16}
            assert r["chosen"]["pod_header"] == min(r["cost"], key=r["cost"].get)
            assert r["chosen"]["http"] == 200 and r["chosen"]["echo_matches"]
        assert (
            median(r["probe_elapsed_ms"] for r in rows)
            == load("summary")["simulator"]["median_probe_elapsed_ms"][policy]
        )
    d = load("live-epp")
    r = check_epp.check(d)
    observations = {
        row["x-request-id"]: row
        for row in map(json.loads, d["picker_log"])
        if row["body"] == "Candidate pods for picking"
    }
    print("ID         waiting A/B   score A/B  reply     ms")
    for trial, probe in zip(d["runs"], r["probes"]):
        assert probe["epp_and_direct_snapshots_match"]
        uid = trial["probe"]["id"]
        row = observations[uid]
        scores = {
            e["Endpoint"]["Name"]: e["Score"] for e in row["endpoints-weighted-score"]
        }
        waits = [trial["before"][p]["waiting"] for p in "ab"]
        print(
            f"{uid[:8]}      {waits[0]}/{waits[1]}          {scores['a']}/{scores['b']}       {probe['chosen'].upper()}   {probe['ms']:7.2f}"
        )
    print(
        f"{r['verified_replies']} verified replies, {r['proxy_access_lines']} proxy rows."
    )
    # Both stamps come from EPP. This interval does not measure network time.
    first = observations[d["runs"][0]["probe"]["id"]]

    def stamp(s):
        return datetime.fromisoformat(s[:26])

    age = {
        e["Endpoint"]["Name"]: (
            stamp(first["timestamp"]) - stamp(e["Endpoint"]["UpdateTime"])
        ).total_seconds()
        for e in first["endpoints-weighted-score"]
    }
    print(
        f"First probe, EPP log minus update    A {1000 * age['a']:.2f} ms   B {1000 * age['b']:.2f} ms"
    )


def members():
    d = load("live-membership")
    counts = check_epp.check(d)
    print("members   waiting A/B   score A/B  reply   full ms")
    for r in counts["probes"]:
        m = "".join(r["eligible"]).upper()
        wait = r["waiting_direct"]
        assert all(r["waiting_epp"][k] == wait[k] for k in r["eligible"])
        a, b = r["scores"]["a"], r["scores"].get("b", "-")
        print(
            f"{m:<9}     {wait['a']}/{wait['b']}          {a}/{b}       {r['destination'].upper()}   {r['full_ms']:7.2f}"
        )
    test = d["runs"][1]["direct_b"]
    print(
        f"Direct to B during withdrawal    HTTP {test['status']}, {test['elapsed_ms']:.2f} ms"
    )
    print(
        f"{counts['reloads']} reloads, {counts['epp_restarts']} restarts, {counts['verified_replies']} verified replies."
    )


def compare_scores(inputs, answers):
    assert len(inputs) == len(answers)
    for rows, results in zip(inputs, answers):
        assert len(rows) == len(results)
        waits = [r["Waiting"] for r in rows if r.get("Waiting") is not None]
        lo, hi = min(waits), max(waits)
        for r, result in zip(rows, results):
            wait = r.get("Waiting")
            score = None if wait is None else 1 if lo == hi else (hi - wait) / (hi - lo)
            assert result == dict(
                Replica=r["Replica"],
                Waiting=wait,
                Matched=r.get("Matched"),
                QueueScore=score,
                PrefixScore=(r.get("Matched") or 0) / 2,
            )


def scores():
    output = load("scores")
    compare_scores(load("scores", LAB), output)
    print("                    A / B")
    print("case    waiting   matches    queue    prefix")
    for i, pair in enumerate(output, 1):
        line = []
        for key in ("Waiting", "Matched", "QueueScore", "PrefixScore"):
            line.append(
                "/".join(str(r[key]) if r[key] is not None else "-" for r in pair)
            )
        print(f"{i:>3}       {line[0]:<10}{line[1]:<10}{line[2]:<9}{line[3]}")


def third():
    output = load("scored", EXAMPLES)
    compare_scores(load("candidates", EXAMPLES), output)
    print("C waiting   A queue   A sum   B sum    higher sum")
    for rows in output:
        a, b = rows[:2]
        assert a["Waiting"] == a["Matched"] == 1 and b["Waiting"] == b["Matched"] == 0
        c = "absent"
        if len(rows) == 3:
            c = rows[2]["Waiting"]
            if c is None:
                c = "unknown"
            assert rows[2]["QueueScore"] in (0, None) and rows[2]["PrefixScore"] == 0
        # A lab calculation on the plugin outputs. No dispatch occurs.
        x, y = [r["QueueScore"] + r["PrefixScore"] for r in (a, b)]
        best = "A" if x > y else "B" if x < y else "tie"
        print(f"{c!s:<9}   {a['QueueScore']:>6.2f}   {x:>5.2f}   {y:>5.2f}    {best}")


def weights():
    d = load("scored-route")
    assert d["delay_ms_per_simulator_request"] == 400
    print("weights Q/P   totals A/B   reply   dispatch to echo (ms)")
    for q, p in [(2, 1), (1, 2)]:
        rows = [r for r in d["trials"] if r["weights"] == dict(queue=q, prefix=p)]
        assert len(rows) == 3
        durations = []
        for r in rows:
            assert r["warm_hit_deltas"] == [0, 16]
            assert (
                r["A_before_dispatch"]["running"]
                == r["A_before_dispatch"]["waiting"]
                == 1
            )
            assert (
                r["load_at_scoring"]["B"]["running"]
                == r["load_at_scoring"]["B"]["waiting"]
                == 0
            )
            totals = {
                s["Replica"]: q * s["QueueScore"] + p * s["PrefixScore"]
                for s in r["plugin_scores"]
            }
            assert totals == r["lab_scores"] == {"A": p, "B": q}
            who = max(totals, key=totals.get)
            result = r["response"]
            assert who == r["selected"] == result["pod_header"]
            assert (
                result["http"] == 200
                and result["echo_matches"]
                and result["id"] == r["condition"]
            )
            durations.append(r["dispatch_through_echo_ms"])
        winner = "queue" if q > p else "prefix"
        assert median(durations) == d["median_dispatch_through_echo_ms"][winner]
        print(
            f"    {q}/{p}          {p}/{q}        {who}     "
            + " ".join(f"{x:7.2f}" for x in durations)
        )


def discovery():
    base, fault, repair = [
        (DATA / f"{name}.yaml").read_text() for name in ("base", "broken", "repaired")
    ]
    assert base == repair and base != fault
    assert fault.replace("app: deliberately-no-match", "app: inference-bridge") == base
    print("run    Pod names per 3 calls    healthy    broken    repaired")
    for i, d in enumerate([load("kind"), load("kind-2")], 1):
        assert len(d["bridge"]) == 2 and d["cleaned_up"]
        assert len(d["one_tunnel"]) == 3 and len(set(d["one_tunnel"])) == 1
        assert d["broken"]["unchanged_pods"] and not d["broken"]["ready_endpoints"]
        assert d["broken"]["request"]["status"] == 0
        assert d["healthy"]["status"] == d["repaired"]["status"] == 200
        print(
            f" {i}             1                   {d['healthy']['status']}    {d['broken']['request']['error']}     {d['repaired']['status']}"
        )
    print("No ready destinations for the broken Service. Both Pod IDs stayed.")


def rollout():
    print("run   immediate    after 5 s    replacement    healed    rolled")
    for i, d in enumerate([load("kind"), load("kind-2")], 1):
        a = d["solo"][0]["pod"]
        labels = {p["name"]: "A" if p["name"] == a else "B" for p in d["pool"]}

        def dest(label):
            if label not in d:
                return "-"
            rows = d[label]
            assert len(rows) == 10 and len({r["id"] for r in rows}) == 10
            assert all(r["status"] == 200 and r["echo"] for r in rows)
            return "".join(labels[r["pod"]] for r in rows)

        pool, replaced, rolled = [
            {p["uid"] for p in d[k]} for k in ("pool", "replaced", "rolled")
        ]
        assert len(pool & replaced) == 1 and not (replaced & rolled)
        for k in ["solo", "healed", "afterrollout"]:
            assert len(d[k]) == 1 and d[k][0]["status"] == 200 and d[k][0]["echo"]
        if isinstance(d["during"], list):
            assert d["during"][0]["status"] == 200 and d["during"][0]["echo"]
            during = d["during"][0]["status"]
        else:
            assert (
                d["during"]["request_failed"]
                and "timed out" in (DATA / "replacement-window.txt").read_text()
            )
            during = "timeout"
        print(
            f" {i}    {dest('pair')}   {dest('settled'):<10}    {during!s:<8}      {d['healed'][0]['status']}       {d['afterrollout'][0]['status']}"
        )
    assert d["pause_seconds"] == 5
    for pod in sorted(labels, key=labels.get):

        def delta(key):
            k = "vllm:prefix_cache_" + key
            return int(
                d["metrics_after_settled"][pod][k]
                - d["metrics_after_pair"][pod].get(k, 0)
            )

        calls = dest("settled").count(labels[pod])
        assert delta("queries") == calls * 17
        print(
            f"Run 2, second burst    {labels[pod]}   {calls} calls    {delta('hits'):2} hits / {delta('queries'):3} queries"
        )


def scaled():
    d = load("autoscale")
    result = check_scaling.check(d)
    assert result == load("autoscale-summary")
    return d, result


def scale():
    d, s = scaled()
    print("Driver seconds from launching the clients")
    for key in ["load_observed", "scale_up", "ready_two", "additional_reply"]:
        print(f"{key:<18} {s['observations_s_since_burst_launch'][key]:6.3f}")
    print("Direct snapshot       running   waiting")
    for name in ("original", "additional"):
        point = s["load_snapshot"][name]
        print(f"{name:<21} {point['running']:5} {point['waiting']:9}")
    assert (
        sum(sum(pair.values()) for pair in s["load_snapshot"].values())
        == d["parameters"]["clients"]
    )


def clients():
    d, s = scaled()
    assert s["requests_started"] == s["verified_echoes"] == 170
    a = d["initial"][0]["pod"]
    cutoff = s["first_additional_reply_client_s"]
    rows = d["clients"]
    first = min((r for r in rows if r["pod"] != a), key=lambda row: row["receive_s"])
    print(f"First B on client clock    {cutoff:.3f} s    {first['id']}")
    print("window            A     B   total   median ms")
    before = [r for r in rows if r["receive_s"] < cutoff]
    after = [r for r in rows if r["send_s"] > cutoff]
    across = [r for r in rows if r["send_s"] <= cutoff <= r["receive_s"]]
    for name, group in [("before", before), ("across", across), ("after", after)]:
        count = sum(r["pod"] == a for r in group)
        latency = (
            f"{median(r['elapsed_ms'] for r in group):9.2f}"
            if name != "across"
            else " excluded"
        )
        print(f"{name:<14}{count:5} {len(group) - count:5} {len(group):7}   {latency}")
    assert len(before) + len(across) + len(after) == len(rows)
    print(
        f"Verified {len(rows)} of {len(rows)}. A {s['destinations']['original']}, B {s['destinations']['additional']}."
    )


def missing():
    d, s = scaled()
    seconds = s["observations_s_since_burst_launch"]
    print("Driver seconds from launch")
    for key in [
        "metric_unavailable",
        "hpa_lost_signal",
        "drained",
        "restore_signal",
        "metric_restored",
        "ready_one",
    ]:
        print(f"{key:<22} {seconds[key]:6.3f}")
    print(
        f"Verified replies observed during HPA error   {s['replies_observed_while_hpa_blind']}"
    )
    blind = [
        r
        for r in d["timeline"]
        if d["milestones"]["drained"] <= r["s"] < d["milestones"]["restore_signal"]
    ]
    print(f"After drain, {len(blind)} samples with no metric and two ready Pods.")
    print(
        f"Zero observed to one ready endpoint    {s['recovery_after_signal_restored_s']:.3f} s"
    )


def evidence():
    """Read two different discovery paths and keep their observations separate."""
    files = load("live-membership")
    checked = check_epp.check(files)
    assert "file discovery" in files["scope"]
    print("Picker with file discovery")
    for row in checked["probes"]:
        candidates = "".join(row["eligible"]).upper()
        winner = row["destination"].upper()
        print(f"  {row['phase']:9} candidates {candidates:2}   reply {winner}")

    run = load("kind-2")
    names = {pod["name"] for pod in run["pool"]}
    assert len(names) == 2 and run["pause_seconds"] == 5
    print("Kind Service, second run")
    for key, when in (("pair", "immediate"), ("settled", "after 5 s")):
        calls = run[key]
        served = {row["pod"] for row in calls}
        assert len(calls) == len({row["id"] for row in calls}) == 10
        assert served <= names
        assert all(row["status"] == 200 and row["echo"] for row in calls)
        print(f"  {when:9} replies {len(calls)}      distinct Pods {len(served)}")


VIEWS = (
    placement,
    eviction,
    prefix,
    join,
    queue,
    members,
    scores,
    third,
    weights,
    discovery,
    rollout,
    scale,
    clients,
    missing,
    evidence,
)


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Use Python without -O so evidence checks run.")
    choices = {view.__name__: view for view in VIEWS}
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("view", choices=[*choices, "all"])
    name = p.parse_args().view
    for view in VIEWS if name == "all" else [choices[name]]:
        view()
