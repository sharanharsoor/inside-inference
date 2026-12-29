"""Offline consistency checks for the lab. Requires only Python 3.10+."""
from pathlib import Path
import hashlib
import json
from statistics import median

BASE=Path(__file__).resolve().parent.parent
ROOT=BASE/"inference-results"
if not __debug__:
    raise SystemExit("Run Python without -O so checks remain enabled.")

def data(key):
    return json.loads((ROOT/("phase"+key+".json")).read_text())

def lines(key):
    return [json.loads(s) for s in (ROOT/("phase"+key+".jsonl")).read_text().splitlines() if s.strip()]

def done(number, message):
    print(f"PASS {number}  {message}")

host=data("00/host")
assert host["chip"] == "Apple M4 Pro" and int(host["memory-bytes"]) == 48*1024**3
assert host["host-architecture"]=="arm64" and "0.4.0" in host["isolated-cli-version"]
done(0,"Host inventory, architecture and CLI")
for name,active,other in [("base","8380","8381"),("planned","8380","8381"),
                          ("changed","8381","8380"),("restored","8380","8381")]:
    sample=data("01/"+name)
    assert sample["health"][active]["status"]==200 and sample["metrics"]["status"]==200
    assert sample["health"][other]["error"]=="ConnectionRefusedError"
assert data("01/hosted-summary")["turns"]["same_id"]
for suffix in ("","-changed","-restored"):
    r=data("01/retention"+suffix)["rows"]
    assert [x["backend_calls"] for x in r]==[1,0,1,1,0,1,0]
    assert [x["code"] for x in r]==[200,200,200,200,404,200,200]
    assert 86390<=r[0]["ttl"]<=86400 and r[3]["ttl"]==-2
    linked,manual=(r[i]["messages_seen"][0] for i in (3,5))
    assert [(m["role"],m["content"]) for m in linked]==[(m["role"],m["content"]) for m in manual]
    assert [m["role"] for m in linked]==["user","assistant","user"]
    assert all(m.get("id") for m in linked[:2]) and all("id" not in m for m in manual)
    assert r[3]["request"]["previous_response_id"]==r[0]["id"]
    assert r[2]["answer"]=="UNKNOWN" and r[3]["answer"]==r[5]["answer"]=="ORD-42"
assert data("01/post-restart")["id"]==data("01/retention")["rows"][0]["id"]
for case in data("01/regression"):
    before,after=case["runs"]
    assert (before["code"],after["code"])==(1,0) and before["failures"] and not after["failures"]
stage=data("01/live-staging")["rows"]
assert [x["stored_port"] for x in stage]==[8081,8081,8080,8080,8080]
assert [x["pending"] for x in stage]==[False,False,True,True,False]
assert stage[1]["remote_guidance"] and stage[2]["pending_guidance"] and stage[3]["unchanged"]
for i,row in enumerate(stage):
    assert row["fixed_status_reports_running"]
    assert [k for k,v in row["health"].items() if v==200]==["8470" if i==4 else "8471"]
done(1,"21 storage calls, port moves, CLI regressions and live pending activation")
for mode,calls in zip(("off","exact","semantic","relaxed"),(18,14,10,8)):
    result=data("02/"+mode+"-full")
    assert len(result["trials"])==18
    assert result["fixture_count"]==sum(t["calls"] for t in result["trials"])==calls
s={t["label"]:t for t in data("02/semantic-full")["trials"]}
assert s["negated"]["calls"]==1 and s["negation2"]["calls"]==s["scope2"]["calls"]==0
assert s["scope1"]["reply"]==s["scope2"]["reply"]==s["negation2"]["reply"]
for trial,n in zip(("off17","exact17","semantic17","semantic18"),(4,4,2,2)):
    z=data("02/bill"+trial)["rows"]
    assert len(z)==4 and sum(r["expected"]==r["actual"] for r in z)==n
joined=data("02/joined")
assert len(joined)==11 and all(t["request_id"] in t["access"] for t in joined)
decisions={x["label"]:x["decision"] for x in joined}
rules={"other":"fallback-route","math":"math-route","computer science":"computer-science-route"}
d3=data("02/d3")["rows"]
graded=[x for x in d3 if x["expected"]]
assert len(d3)==9 and len(graded)==7 and all(x["response"]["choice"]==x["expected"] for x in graded)
assert sum(decisions[x["label"]]==rules[x["expected"]] for x in graded)==6
done(2,"11 routes, nine direct decisions, 72 cache probes and 16 ledger queries")
tokens=data("03/tokenization")
assert len(tokens["chat_ids"])==38 and tokens["raw_question_token_count"]==8
kv=data("03/kv-decode-comparison")
n=len(kv["generated_token_ids"])
assert kv["all_step_logits_close"] and kv["all_step_greedy_tokens_match"] and n==12
assert sum(range(38,38+n))==kv["uncached_input_positions_total"]==522
assert kv["cached_fresh_input_positions_total"]==kv["final_cache_tokens"]==38+n-1
done(3,"38 prompt positions, 12 emissions, 522 versus 49 input positions")
steps=data("04/batching")["engine_steps"]
assert next(x["step"] for x in steps if x["prefills"] and x["decodes"])==5
c=data("04/concurrency")["measured"]
assert [x["concurrency"] for x in c]==[1,2,4] and all(x["successful"]==8 for x in c)
assert [round(x["output_tokens"]/x["wall_s"]) for x in c]==[360,712,1170]
assert [round(x["e2e_median_s"]*1000) for x in c]==[168,178,217]
for budget,parts,pause,first in [(512,[511,511,378],1332,3547),(1024,[1023,377],2389,3513)]:
    t=data(f"04/cpu-{budget}")["trials"]
    assert len(t)==3 and all([x["prompt_positions"] for x in y["chunks"]]==parts for y in t)
    assert round(median(y["a_longest_gap_ms"] for y in t))==pause
    assert round(median(y["b_first_text_ms"] for y in t))==first
a=data("04/cancel")
assert a["after_recovery"]["kv_fraction"]==a["before"]["kv_fraction"]
assert a["after_recovery"]["running"]==a["after_recovery"]["waiting"]==0
done(4,"Mixed iteration 5, concurrency, two CPU budgets and post-cancel idle state")
geo=data("05/geometry")
assert geo["snapshot"]["inferred_active_blocks"]==5 and geo["pool"]["reported_blocks"]==1365
assert len(lines("05/toy-prefix-blocks"))==5
for name,group in data("05/comparison")["medians"].items():
    assert group["off"]["prefix_hits"]==0
    assert group["on"]["prefix_hits"]==(1024 if name=="warm" else 0)
    if name=="warm":
        assert [round(group[s]["server_ttft_ms"]) for s in ["off","on"]]==[2566,43]
        assert group["on"]["computed"]==8
for size,nrows,context,expected in [(32,630,12986,[0,1,1,1,0]),(48,441,12800,[0]*5)]:
    t=data(f"05/iterations{size}")["rows"]
    assert len(t)==nrows and sum(r[1] for r in t)==context
    assert [r["delta"]["num_preemptions_total"] for r in data(f"05/preempt{size}")["results"]]==expected
read=data("05-transfer/roundtrip")["reader"]
assert read["all_greedy_ids_equal"] and len(read["rejected_controls"])==7
pairs=data("05-transfer/transfer-benchmark")["trials"]
assert len(pairs)==32 and all(r["recomputed"]["first_id"]==r["restored"]["first_id"] for r in pairs)
done(5,"Block geometry, warm reuse, active preemption and process handoff")
audit=data("06/stream-audit")
assert audit["sglang"]["prompt_plan_sha256"]==audit["vllm"]["prompt_plan_sha256"]
for engine,path in [("sglang","mac3-online"),("vllm","vllm-cpu")]:
    assert len(lines("06/"+path+"/workload"))==72
    assert sum(r["requests"] for r in audit[engine]["by_concurrency"].values())==72
assert len(lines("06/schema/events"))==15
assert sum(len(x["events"]) for x in data("06/pressure/pressure-summary")["results"].values())==28
done(6,"144 streams, 28 pressure probes and 15 schema tests")
draft=data("07/cached-draft")
assert draft["all_match_full_prefix_reference"]
assert [case["summary"]["draft_faster_in_pairs"] for case in draft["cases"]]==[6,0]
assert len(data("07/kv-precision")["trials"])==72
done(7,"Draft equivalence, paired outcomes and 72 precision trials")
for label,count in [("live-epp",4),("live-prefix",5),("live-membership",3)]:
    check=data("08/"+label)
    assert check["cleaned_up"] and len(check["runs"])==count
assert all(s["busy"] != s["probe"]["backend"] for s in data("08/live-epp")["runs"])
assert [s["probe"]["backend"] for s in check["runs"]]==["b","a","b"]
assert check["picker_before"]==check["picker_after"]
hpa=data("08/autoscale")
assert len(hpa["clients"])==170 and hpa["cleaned_up"]
assert all(t["status"]==200 and t["id_match"] and t["echo"] for t in hpa["clients"])
m=hpa["milestones"]
assert m["ready_two"]<m["hide_signal"]<m["metric_restored"]<m["ready_one"]
done(8,"Live picker, changing membership, prefix probes and 170 autoscaling replies")
assert [s["code"] for s in data("09/trace")]==[502,502,502,200,200,200,503,502,200]
for pool,fault in [("pool-real","picker-fault"),("pool-repeat","picker-repeat")]:
    runs=data("09/"+pool)["runs"]
    assert [r["load"] for r in runs]==[None,"a","b","a","b",None]
    assert sum(sum(r["completed"].values()) for r in runs)==14
    for r in runs:
        trace=r["trace"]
        pick=trace["picker"]
        assert pick["request_id"]==trace["router"]["request_id"] and pick["request_id"] in trace["front"]
        assert pick["target"]==pick["upstream"] and r["answer"]["answer"]=="Blue."
        if r["load"]:
            busy="127.0.0.2:18001" if r["load"]=="a" else "127.0.0.3:18002"
            assert r["queued"][busy]["num_requests_waiting"]>0
            assert pick["scores"][busy]==0 and pick["scores"][pick["target"]]==1
    f=data("09/"+fault)
    assert [(r["router_health"],r["status"],r["completed"]) for r in f]==[(200,200,1),(200,500,0),(200,200,1)]
    assert f[1]["pool"]["upstream"] is None
    for r in f:
        assert r["pool"]["request_id"]==r["router"]["request_id"] and r["pool"]["request_id"] in r["gateway"]
older,newer=[data("09/codec-"+rev)["cases"] for rev in ("release","target-main")]
assert len(older)==len(newer)==6
assert [r["input"] for r in older]==[r["input"] for r in newer]
assert [r["ok"] for r in older]==[True]+[False]*5
assert [r["ok"] for r in newer]==[True]*4+[False]*2
for row in newer[1:3]:
    assert row["result"]["choices"]==older[0]["result"]["choices"]
    assert row["result"]["usage"]==row["input"]["usage"]
assert newer[3]["result"]["choices"][0]["example_unknown_probe"] is True
tests=(ROOT/"phase09/provider-tests.txt").read_text()
assert tests.count("--- PASS: TestVLLMRepliesDecode/")==11
assert tests.count("--- PASS: TestVLLMStreamsTranslateToEveryClient/")==11
done(9,"Two pools, picker outages, 12 translations and 22 provider fixtures")
manifest=BASE/"SHA256SUMS"
if manifest.is_file():
    entries=manifest.read_text().splitlines()
    for line in entries:
        digest,name=line.split("  ",1)
        file=(BASE/name).resolve()
        assert BASE in file.parents and file.is_file()
        assert hashlib.sha256(file.read_bytes()).hexdigest()==digest, name
    print(f"Verified {len(entries)} archived files by SHA-256.")
print("All checks read saved evidence only. No live services were queried.")
