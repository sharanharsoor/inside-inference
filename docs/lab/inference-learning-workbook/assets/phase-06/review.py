"""Check the provenance and request counts before printing the Phase 6 comparison."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median


def read(folder, name):
    return json.loads((folder / (name + ".json")).read_text())


def lines(folder, name):
    return [json.loads(row) for row in (folder / (name + ".jsonl")).read_text().splitlines()]


def require(flag, msg):
    if not flag:
        raise ValueError(msg)


def check_structure(folder):
    rows = read(folder, "structure")
    expected = {(mode, trial) for mode in (False, True) for trial in range(1,4)}
    require(len(rows) == 6 and {(e["schema"], e["trial"]) for e in rows} == expected,
            "Expected three plain and three constrained responses")
    for e in rows:
        require("error" not in e and bool(e["finish"]), "Inspect structured-output errors")
        try:
            payload = json.loads(e["text"])
        except json.JSONDecodeError:
            payload = None
        matches = (isinstance(payload, dict) and set(payload) == {"city", "country"} and
                   all(isinstance(x, str) for x in payload.values()))
        correct = matches and [payload[k].casefold() for k in ("city","country")] == ["paris","france"]
        require(e["valid"] == matches and e["correct"] == correct, "Recheck structured grading")
    return rows


def review(folder, expected, control):
    rows = lines(folder, "prefix")
    require(len(rows) == 21, "One warmup plus twenty measured requests expected")
    require(len({row["label"] for row in rows}) == 21, "Repeated request labels")
    meta = read(folder, "metadata")
    for k in ("tokenizer_sha256", "prompt_plan_sha256"):
        require(meta[k] == expected[k], f"Unmatched {k}")
    require(meta["control"] == control, "Unexpected cache setting")
    if meta["engine"] == "sglang":
        require(meta["disable_radix_cache"] == control and meta["enable_cache_report"],
                "Unexpected SGLang server configuration")
    observed, missing = {}, []
    for row in rows:
        k = row["label"]
        require(row["http"] == 200 and row["generated"] == 16, "Incomplete stream")
        if k == "warmup":
            continue
        require(row["prompt"] == expected["lengths"][k], "Unexpected input token count")
        expected_hits = 1024 if not control and k.endswith("-warm") else 0
        require(row["cached"] == expected_hits, f"Inspect {k}, received {row['cached']} cached")
        if meta["engine"] == "sglang":
            require(row.get("deltas",{}).get("time_to_first_token_seconds_count") == 1,
                    "Expected one isolated TTFT observation per request")
            delta = row["deltas"].get("cached_tokens_total")
            if delta is None:
                # The counter first appeared on the first positive cache hit.
                require(expected_hits == 0, f"No counter evidence for {k}")
                missing.append(k)
            else:
                require(delta == expected_hits, f"API and metrics disagree for {k}")
        observed.setdefault(k.split("-", 1)[1], []).append(row)
    prefix = {}
    for k, items in observed.items():
        require(len(items) == 5, f"Wrong number of requests for {k}")
        prefix[k] = {key:round(median(x[key] for x in items),3)
                     for key in ("prompt", "cached", "first_ms", "total_ms", "server_ttft_ms")
                     if all(key in x for x in items)}
    output = {"metadata":meta, "prefix_medians":prefix}
    if meta["engine"] == "sglang":
        output["without_cached_token_counter"] = missing
    if control:
        return output
    workloads, streams = read(folder, "workload"), lines(folder, "workload")
    require(len(workloads) == 9 and len(streams) == 72, "Missing trial or stream")
    groups = {}
    for c in (1, 2, 4):
        runs = [r for r in workloads if r["concurrency"] == c]
        require(sorted(x["trial"] for x in runs) == [1,2,3], "Expected three distinct trials")
        for r in runs:
            group = [s for s in streams if s["trial"] == r["trial"] and s["concurrency"] == c]
            require(len(group) == r["success"] == 8, "Bad group size")
            require(all(s["http"] == 200 and s["generated"] == 16 and s["prompt"] == 1033
                        for s in group), "Unmatched workload")
        groups[str(c)] = {k:round(median(x[k] for x in runs),3)
            for k in ["success", "wall_s", "first_ms", "total_ms", "tokens_per_s"]}
    output.update(total_streams=len(streams), total_generated=sum(s["generated"] for s in streams),
                  cached_per_workload_request=dict(Counter(s["cached"] for s in streams)),
                  medians_of_three_trials=groups)
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("replay", "online", "control", "vllm", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    opts = p.parse_args()
    ref = json.loads(opts.replay.read_text())
    require(len(ref["rows"]) == 63, "Expected 63 replay checks")
    ref["lengths"] = {row["label"]:row["tokens"] for row in ref["rows"]}
    require(len(ref["lengths"]) == 21, "Expected 21 distinct prompts")
    for row in ref["rows"]:
        require(row["tokens"] == ref["lengths"][row["label"]],"Inconsistent prompt lengths")
        expected_hits = 1024 if row["mode"] == "on" and row["label"].endswith("-warm") else 0
        require(row["hits"] == expected_hits, "Unexpected simulated hit count")
    out = {"sglang":review(opts.online, ref, False), "control":review(opts.control, ref, True),
           "vllm":review(opts.vllm, ref, False), "structure":check_structure(opts.online)}
    with opts.output.open("x") as f:
        print(json.dumps(out, indent=2), file=f)
    print(json.dumps(out, indent=2))
