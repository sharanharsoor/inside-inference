"""Cross-check usage counts against scheduler lines and isolated eviction counters."""
import argparse
import json
from pathlib import Path
import re

from radix_pressure import CAPACITIES, N, check


def read(path):
    return json.loads(path.read_text())


def inspect(run, capacity):
    root=run/str(capacity)
    cfg=read(root/"configuration.json")
    check(cfg["max_total_tokens"]==capacity and cfg["radix_eviction_policy"]=="lru",
          "Unexpected capacity or policy")
    logs=(root/"server.log").read_text()
    check(f"max_total_num_tokens={capacity}," in logs,"Allocation differed from target")
    segments = logs.split("Cache flushed successfully!")[1:]
    check(len(segments)==2,"Need two verified cache resets per server")
    events = [json.loads(row) for row in (root/"events.jsonl").read_text().splitlines()]
    check(len(events)==14,"Expected 14 completions")
    result=[]
    for turn,(chunk,touched) in enumerate(zip(segments, "AB",strict=True)):
        rows=events[7*turn:7*turn+7]
        cold="B" if touched=="A" else "A"
        keys="AB"+touched+"C"+touched+cold+cold
        check("".join(r["key"] for r in rows)==keys,"Unexpected recency trial")
        pick=re.findall(r"Schedule prefill: #picked=1, #left-in-queue=0, #running=0, "
                        r"#preempted=0, kv-free-tokens=(\d+), kv-evictable-tokens=(\d+)",chunk)
        prefill=re.findall(r"Prefill batch, #new-seq: 1, #new-token: (\d+), #cached-token: (\d+)",chunk)
        check(len(pick)==len(prefill)==len(rows)==7,"Expected seven isolated admissions and prefills")
        for i,(e,counts,positions) in enumerate(zip(rows,pick,prefill,strict=True),1):
            free,can_evict=map(int,counts)
            new,hit=map(int,positions)
            locked=capacity-free-can_evict
            check(e["cached"]==hit==locked and hit+new==N,"Usage, schedule and work disagree")
            check(e["finish"]=="length" and e["prompt"]==N and e["generated"]==1,"Unexpected generation")
            check(e["step"]==i and e["touched"]==touched and e["capacity"]==capacity,"Row order")
            expect_hit=i in (3,5,7) or (i==6 and capacity==512)
            check(hit==(N-1 if expect_hit else 0),"Unexpected survivor")
            delta = e["delta"]
            check(delta["num_requests_total"]==1,"Unexpected traffic")
            check(delta.get("cached_tokens_total") in ((0,None) if hit==0 else (hit,)),
                  "Unexpected cache counter")
            need=max(new-free,0)
            evicted=delta.get("evicted_tokens_total")
            passes=delta.get("eviction_duration_seconds_count")
            if need:
                check(need==32 and evicted==N and passes==1,"Expected one 96-position eviction")
            else:
                check(evicted in (None,0) and passes in (None,0),"Unexpected eviction")
            result.append(dict(touch=touched,step=i,key=e["key"],free_at_pick=free,
                               evictable_at_pick=can_evict,derived_protected=locked,
                               fresh=new,cached=hit,deficit=need,evicted_delta=evicted,
                               eviction_pass_delta=passes))
    return {"config":cfg, "events":result,
            "cached":sum(e["cached"] for e in result),
            "fresh":sum(e["fresh"] for e in result),
            "positive_evictions":[e["evicted_delta"] for e in result if e["evicted_delta"]]}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    args=parser.parse_args()
    plan=read(args.run/"plan.json")
    ids=plan["ids"]
    check(len({row[0] for row in ids.values()})==3 and
          len({tuple(row[1:]) for row in ids.values()})==1 and
          all(len(row)==N for row in ids.values()),"Need distinct first tokens and equal suffixes")
    results={str(size):inspect(args.run,size) for size in CAPACITIES}
    for size,case in results.items():
        check(case["fresh"]+case["cached"]==14*N,"Position accounting")
        print(size,case["cached"],"cached,",case["fresh"],"fresh, evictions",case["positive_evictions"])
    summary={"started_utc":plan["started_utc"],"threads":plan["threads"],
             "tokenizer_sha256":plan["tokenizer_sha256"],"results":results,
             "missing_delta":"null means the metric series was not present"}
    with (args.run/"pressure-summary.json").open("x") as stream:
        print(json.dumps(summary,indent=2),file=stream)
