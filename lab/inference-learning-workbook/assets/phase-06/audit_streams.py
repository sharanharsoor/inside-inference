"""Regrade existing fixed-length streams. No engine or network access is needed."""
from argparse import ArgumentParser
from collections import Counter
import json
import math
from pathlib import Path
import re
from statistics import median

from review import read, lines, require


def quantile(values, q):
    return sorted(values)[math.ceil(len(values)*q)-1]


def grade(folder, cfg):
    meta = read(folder,"metadata")
    streams = lines(folder,"workload")
    groups = read(folder,"workload")
    require(len(streams)==72 and len(groups)==9,"Incomplete workload")
    result={}
    for c in [1,2,4]:
        batch=[r for r in streams if r["concurrency"]==c]
        require(len(batch)==24,"Unexpected number of streams")
        window=[r for r in groups if r["concurrency"]==c]
        require(len(window)==3,"Unexpected number of trials")
        require(all(sum(r["trial"]==w["trial"] for r in batch)==w["success"]==8 for w in window),
                "Missing request")
        elapsed=sum(r["wall_s"] for r in window)
        cases=[]
        for i,r in enumerate(batch):
            success=r["http"]==200 and r["prompt"]==1033 and r["generated"]==16 and r["finish"]=="length"
            timely=r["first_ms"]<=cfg.first and r["total_ms"]<=cfg.full
            color=re.search(r"\b(red|blue)\b",r["text"],re.I)
            prediction=color[0].lower() if color else "unscored"
            cases.append({"trial":r["trial"], "in_group":i%8+1,"label":prediction,"success":success,
                          "timely":timely,"qualifies":success and timely and prediction=="red",
                          "answer":r["text"],"first_ms":r["first_ms"],"total_ms":r["total_ms"]})
        count=sum(x["qualifies"] for x in cases)
        result[str(c)]={"trials":len(window),"requests":len(cases),
            "successful":sum(x["success"] for x in cases),"labels":dict(Counter(x["label"] for x in cases)),
            "timely":sum(x["timely"] for x in cases),"qualified":count,
            "sum_wall_seconds":round(elapsed,4),"goodput_requests_per_s":round(count/elapsed,4),
            "p95_first_ms":quantile([x["first_ms"] for x in batch],0.95),
            "p95_total_ms":quantile([x["total_ms"] for x in batch],0.95),
            "median_tail_ms":round(median(x["total_ms"]-x["first_ms"] for x in batch),3),
            "cases":cases}
    return {"version":meta["version"],"engine":meta["engine"],
            "prompt_plan_sha256":meta["prompt_plan_sha256"],
            "tokenizer_sha256":meta["tokenizer_sha256"],"by_concurrency":result}


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--sglang",type=Path,required=True)
    p.add_argument("--vllm",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--first",type=float,default=2000)
    p.add_argument("--full",type=float,default=4000)
    cfg=p.parse_args()
    require(0<cfg.first<=cfg.full, "Expect positive, ordered millisecond limits")
    a,b=grade(cfg.sglang,cfg),grade(cfg.vllm,cfg)
    for k in ("prompt_plan_sha256","tokenizer_sha256"):
        require(a[k]==b[k],f"Check {k}")
    require(a["engine"]=="sglang" and b["engine"]=="vllm","Check input folders")
    for report in (a,b):
        for c,case in report["by_concurrency"].items():
            print(report["engine"],c,{k:v for k,v in case.items() if k!="cases"})
    with cfg.out.open("x") as stream:
        print(json.dumps(dict(sglang=a,vllm=b,first_ms=cfg.first,total_ms=cfg.full,
            rule="Complete stream meeting both deadlines with red as first standalone color, red or blue.",
            scope="Retrospective exercise for one repeated box-color question. Nearest-rank p95."),
            indent=2,allow_nan=False),file=stream)
