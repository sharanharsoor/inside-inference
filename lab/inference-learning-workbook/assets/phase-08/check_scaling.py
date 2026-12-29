"""Check the isolated HPA trace and measure what a caller could observe."""
from collections import Counter
import json
from pathlib import Path
import statistics
import sys


def check(d):
    assert d["cleaned_up"] and d["node"]["architecture"] == "arm64"
    assert len(d["before"]) == len(d["final"]) == 1
    m = d["milestones"]
    assert m["idle"] <= m["burst"] < m["load_observed"] <= m["scale_up"] <= m["ready_two"]
    assert m["additional_reply"] < m["hide_signal"] < m["metric_unavailable"] <= m["hpa_lost_signal"]
    assert m["drained"] < m["restore_signal"] < m["metric_restored"] <= m["scale_down"] <= m["ready_one"]
    rows = d["timeline"]
    assert any(r["external_metric"] == 0 and r["active"] == "True" and r["ready"] == 1 for r in rows)
    assert any(r["external_metric"] and r["external_metric"] > 2 and r["ready"] == 1 for r in rows)
    assert any(r["ready"] == r["hpa_target"] == r["deployment_desired"] == 2 for r in rows)
    blind = [r for r in rows if m["drained"] <= r["s"] < m["restore_signal"]]
    assert len(blind) >= 2 and all(r["external_metric"] is None and r["active"] == "False" for r in blind)
    assert all(r["ready"] == r["deployment_desired"] == len(r["traffic_endpoints"]) == 2 for r in blind)
    assert all(not r["metric_endpoints"] for r in blind)
    assert all(row["vllm:num_requests_waiting"] == row["vllm:num_requests_running"] == 0
               for row in d["drained_metrics"].values())
    assert len(d["drained_metrics"]) == 2
    assert rows[-1]["ready"] == rows[-1]["deployment_desired"] == rows[-1]["hpa_target"] == 1
    for name in ("initial", "during_outage", "recovered"):
        assert d[name][0]["status"] == 200 and d[name][0]["echo"]
    valid = [r for r in d["clients"] if r["status"] == 200 and r["echo"] and r["id_match"]]
    assert len(set(r["id"] for r in d["clients"])) == len(d["clients"])
    a = d["initial"][0]["pod"]
    all_pods = {r["pod"] for r in valid}
    assert len(all_pods) == 2 and a in all_pods
    assert d["recovered"][0]["pod"] in all_pods
    assert set(d["during_load"]) == all_pods == set(d["drained_metrics"])
    assert any(r["reason"] == "FailedGetExternalMetric" for r in blind)
    during = {"original" if pod == a else "additional":
              {k: int(sample["vllm:num_requests_" + k]) for k in ("running", "waiting")}
              for pod, sample in d["during_load"].items()}
    while_blind = [r for r in valid if m["hpa_lost_signal"] < r["observed_s"] < m["restore_signal"]]
    observed = {name: round(t - m["burst"], 3) for name,t in m.items() if name != "idle"}
    counts = dict(Counter("original" if r["pod"] == a else "additional" for r in valid))
    latency = {}
    # Group by first moment the client received a reply from the extra Pod.
    # Omit requests in flight across that boundary.
    split = min(r["receive_s"] for r in valid if r["pod"] != a)
    for label, group in [("completed_before_extra_reply", [r for r in valid if r["receive_s"] < split]),
                         ("started_after_extra_reply", [r for r in valid if r["send_s"] > split])]:
        latency[label] = {"n":len(group), "median_ms":statistics.median(r["elapsed_ms"] for r in group) if group else None}
    assert sum(e["count"] for e in d["hpa_events"] if e["reason"] == "SuccessfulRescale") >= 2
    return {"scope":"Kind HPA and real queue counters, 450 ms synthetic service delay. No GPU.",
            "observations_s_since_burst_launch":observed,
            "first_additional_reply_client_s":split,
            "peak_observed_outstanding":max(r["external_metric"] or 0 for r in rows),
            "no_metric_after_drain_s":round(m["restore_signal"] - m["drained"], 3),
            "recovery_after_signal_restored_s":round(m["ready_one"] - m["metric_restored"], 3),
            "requests_started":len(d["clients"]), "verified_echoes":len(valid),
            "failures":len(d["clients"])-len(valid), "destinations":counts,
            "load_snapshot":during,
            "replies_observed_while_hpa_blind":len(while_blind),
            "replicas_observed_while_hpa_blind":len({r["pod"] for r in while_blind}),
            "window_boundary_excluded":len(valid) - sum(x["n"] for x in latency.values()),
            "latency_by_client_window":latency, "events":d["hpa_events"]}


if __name__ == "__main__":
    print(json.dumps(check(json.loads(Path(sys.argv[1]).read_text())), indent=2))
