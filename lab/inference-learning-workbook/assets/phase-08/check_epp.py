"""Join client, EPP, proxy and simulator evidence on the lab request ID."""
from pathlib import Path
import json
import statistics
import sys


def routes(d):
    assert d["cleaned_up"]
    access={r["request_id"]:r for r in d["proxy"]}
    assert len(access)==len(d["proxy"])
    logs=[json.loads(line) for line in d["picker_log"] if line.startswith("{")]
    assert any("file-discovery mode" in r["body"] for r in logs)
    pickers={r["x-request-id"]:r["plugin"] for r in logs if r["body"]=="Running picker plugin"}
    candidates={r["x-request-id"]:r["endpoints-weighted-score"] for r in logs if r["body"]=="Candidate pods for picking"}
    assert set(pickers)==set(candidates)==set(access)
    for uid,record in access.items():
        assert int(record["status"])==200
        assert record["upstream"]==record["target"]
        assert pickers[uid].startswith("max-score-picker/")
        scores=record["scores"]
        if isinstance(scores,str):
            scores=json.loads(scores)
        candidate_scores={s["Endpoint"]["Address"]+":"+s["Endpoint"]["Port"]:s["Score"]
                          for s in candidates[uid]}
        assert len(candidate_scores) in ((1,2) if "file_events" in d else (2,)) and candidate_scores==scores
        assert scores[record["upstream"]]==max(scores.values())
    return access,candidates


def prefix(d):
    access,candidates=routes(d)
    assert len(d["runs"])==5 and len(access)==4
    rows=[]
    for i,r in enumerate(d["runs"]):
        assert r["id_matches"] and r["echo"] and r["http"]==200
        pod=r["chosen"]
        scores=None
        if r["sent_to"]=="proxy":
            assert d["addresses"][pod]==access[r["id"]]["upstream"]
            scores={x["Endpoint"]["Name"]:x["Score"] for x in candidates[r["id"]]}
        else:
            assert r["sent_to"]==pod and r["id"] not in access
        if i:
            assert d["runs"][i-1]["after"]==r["before"]
        untouched="a" if pod=="b" else "b"
        assert r["before"][untouched]==r["after"][untouched]
        def delta(metric):
            return r["after"][pod][metric]-r["before"][pod].get(metric,0)
        rows.append({"prompt":r["prompt"],"entry":r["sent_to"],"selected":pod,
                     "scores":scores,"queries":delta("queries"),"hits":delta("hits")})
    assert len({r["id"] for r in d["runs"]})==5
    return {"verified_replies":5,"proxy_access_lines":len(access),"observations":rows}


def queue(d):
    assert len(d["runs"])==4
    access,candidates=routes(d)
    assert len(access)==5
    addresses=d["addresses"]
    all_requests=[d["smoke"]]
    assert access[d["smoke"]["id"]]["upstream"]==addresses[d["smoke"]["backend"]]
    rows=[]
    for run in d["runs"]:
        busy=run["busy"]
        free="b" if busy=="a" else "a"
        all_requests.extend(run["background"])
        all_requests.append(run["probe"])
        for request in run["background"]:
            assert request["backend"]==busy and request["id"] not in access
        probe=run["probe"]
        assert probe["backend"] in ("a","b")
        assert addresses[probe["backend"]]==access[probe["id"]]["upstream"]
        seen=candidates[probe["id"]]
        snapshot={e["Endpoint"]["Name"]:{"waiting":e["Endpoint"]["WaitingQueueSize"],
                                         "running":e["Endpoint"]["RunningRequestsSize"]} for e in seen}
        scores={x["Endpoint"]["Name"]:x["Score"] for x in seen}
        rows.append({"busy":busy,"waiting":run["before"][busy]["waiting"],
                     "idle_waiting":run["before"][free]["waiting"],
                     "epp_and_direct_snapshots_match":snapshot==run["before"],
                     "busy_score":scores[busy],"idle_score":scores[free],
                     "chosen":probe["backend"],"ms":probe["elapsed_ms"]})
    assert len(all_requests)==len(set(r["id"] for r in all_requests))==17
    assert all(r["status"]==200 and r["echo"] and r["id"]==r["returned_id"] for r in all_requests)
    assert all(r["running"]==0 and r["waiting"]==0 for r in d["drained"].values())
    return {"verified_replies":len(all_requests),"proxy_access_lines":len(access),
            "lighter_replica_selected":sum(r["busy"]!=r["chosen"] for r in rows),
            "median_proxy_probe_ms":round(statistics.median(r["ms"] for r in rows),2),
            "probes":rows}


def membership(d):
    access,candidates=routes(d)
    assert len(access)==4 and len(d["runs"])==3
    assert d["picker_before"]==d["picker_after"] and d["picker_after"].endswith(" 0 true")
    events=[json.loads(line)["body"] for line in d["file_events"]]
    assert "watching endpoints file for changes" in events
    reloads=events.count("endpoints file changed, reloading")
    assert reloads>=2 and not any("failed to reload" in line for line in events)
    rows=[]
    requests=[d["smoke"]]
    direct=d["runs"][1]["direct_b"]
    assert direct["backend"]=="b" and direct["id"] not in access
    requests.append(direct)
    for r,phase in zip(d["runs"],("initial","withdraw","restore")):
        items=r["background"]
        assert len(items)==3 and all(t["backend"]=="a" and t["id"] not in access for t in items)
        requests.extend(items)
        probe=r["probe"]
        requests.append(probe)
        uid=probe["id"]
        member_scores={c["Endpoint"]["Name"]:c["Score"] for c in candidates[uid]}
        observed={e["Endpoint"]["Name"]:e["Endpoint"]["WaitingQueueSize"] for e in candidates[uid]}
        assert sorted(member_scores)==r["members"]
        assert d["addresses"][probe["backend"]]==access[uid]["upstream"]
        rows.append({"phase":phase,"eligible":r["members"],"waiting_direct":{k:v["waiting"] for k,v in r["before"].items()},
                     "waiting_epp":observed,"scores":member_scores,"destination":probe["backend"],
                     "full_ms":probe["elapsed_ms"]})
    assert len(requests)==len({r["id"] for r in requests})==14
    assert all(r["status"]==200 and r["echo"] and r["id"]==r["returned_id"] for r in requests)
    assert all(r["running"]==0 and r["waiting"]==0 for r in d["drained"].values())
    return {"verified_replies":len(requests),"proxy_access_lines":len(access),"reloads":reloads,
            "direct_b_during_withdrawal":direct["status"],"epp_restarts":0,"probes":rows}


def check(d):
    if "file_events" in d:
        return membership(d)
    return prefix(d) if "simulated_cache" in d else queue(d)


if __name__=="__main__":
    print(json.dumps(check(json.loads(Path(sys.argv[1]).read_text())),indent=2))
