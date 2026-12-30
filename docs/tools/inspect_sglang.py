"""Inspect Chapter 6 offline with Python 3.9 or later.

Read archived CPU results and check them against individual events.
No model, inference server or third-party packages are needed.
"""

import argparse
import json
import re
from collections import Counter
from math import ceil
from pathlib import Path
from statistics import median
from textwrap import fill

DATA = Path(__file__).resolve().parents[1] / "lab/inference-results/phase06"
SERVICES = {"SGLang": "mac3-online", "vLLM": "vllm-cpu"}
CASES = ("cold", "warm", "early-change", "unrelated")
LABELS = ["warmup"] + [f"{i:02}-{case}" for i in range(1, 6) for case in CASES]
PREFILL = re.compile(
    r"Prefill batch, #new-seq: (\d+), #new-token: (\d+), "
    r"#cached-token: (\d+), .*?#pending-token: (\d+)"
)


def check(ok, reason):
    if not ok:
        raise SystemExit(f"Evidence check failed. {reason}")


def read(name):
    return json.loads((DATA / f"{name}.json").read_text(encoding="utf-8"))


def lines(name):
    data = (DATA / f"{name}.jsonl").read_text(encoding="utf-8")
    return [json.loads(line) for line in data.splitlines()]


def medians(rows, fields):
    return {key: round(median(r[key] for r in rows), 3) for key in fields}


def expected_prompt(label):
    return 1033 if label.endswith(("-cold", "-early-change")) else 1032


def radix():
    """Check the simulated split, lock, leaf removals and complete pages."""
    data = read("radix")
    a, b, events = data["A"], data["B"], data["events"]
    shared = 0
    for left, right in zip(a, b):
        if left != right:
            break
        shared += 1
    actions = [
        "insert A",
        "look up B",
        "insert B tail",
        "negative controls",
        "pin A",
        "request one slot",
        "look up both again",
        "release A",
        "evict remaining slots",
    ]
    check(
        [e["action"] for e in events] == actions and len(a) == len(b) == 5,
        "Unexpected radix walk.",
    )
    start, lookup, add, controls, _, free, again, _, end = events
    tail = len(b) - shared
    slots = list(range(101, 101 + len(a)))
    check(
        start["hit"] == controls["early_change"] == controls["other_namespace"] == 0
        and shared == lookup["hit"] == again["hit_B"]
        and lookup["slots"] == slots[:shared]
        and add["new_slots"] == free["freed"] == [106, 107]
        and tail == len(free["freed"])
        and again["hit_A"] == len(a)
        and end["freed"] == [slots[shared:], slots[:shared]],
        "The split, controls or freed slot IDs disagree.",
    )
    print(f"Simulated slots. A {a} and B {b}")
    print("action                 indexed  protected  evictable")
    indexed = protected = 0
    for event in events:
        action = event["action"]
        if action == "insert A":
            indexed = len(a)
        elif action == "insert B tail":
            indexed += tail
        elif action == "pin A":
            protected = len(a)
        elif action == "request one slot":
            indexed -= tail
        elif action == "release A":
            protected = 0
        elif action == "evict remaining slots":
            indexed -= sum(map(len, event["freed"]))
        available = indexed - protected
        check(
            (indexed, protected, available)
            == (event["indexed"], event["protected"], event["evictable"]),
            f"Slot accounting differs at {action}.",
        )
        print(f"{action:22} {indexed:7} {protected:10} {available:10}")
    pages = {str(p): shared // p * p for p in (1, 2, 4)}
    check(pages == data["prefix_hits_by_page_size"], "Page boundaries differ.")
    print(
        f"One requested slot freed {free['freed']}. A kept {len(a)}, B kept {shared}."
    )
    print("Hits by page size   " + "   ".join(f"{p} -> {n}" for p, n in pages.items()))

    rows = read("radix-replay")["rows"]
    check(len(rows) == 3 * len(LABELS), "Incomplete tokenizer replay.")
    print("\nPrompt IDs only, unlimited slots")
    print("cache  page  probes  hits per warm prompt  final indexed")
    for i, (mode, page) in enumerate((("on", 1), ("on", 32), ("off", 1))):
        group = rows[i * len(LABELS) : (i + 1) * len(LABELS)]
        indexed = 0
        for label, row in zip(LABELS, group):
            n = expected_prompt(label)
            hits = 1024 if mode == "on" and label.endswith("-warm") else 0
            if mode == "on":
                indexed += n // page * page - hits
            check(
                (row["mode"], row["page"], row["label"]) == (mode, page, label)
                and (row["tokens"], row["hits"], row["indexed"]) == (n, hits, indexed),
                f"Check {label} with {mode} and page size {page}.",
            )
        print(f"{mode:5} {page:5} {len(group):7} {group[2]['hits']:21} {indexed:14}")


def requests():
    """Display both first answers and their separate usage reports."""
    env, meta = read("environment"), read("mac3-online/metadata")
    local, web = read("mac2-offline/offline"), read("mac3-online/first")
    a, b = local["usage"], web["usage"]
    reason = a["finish_reason"]
    check(
        env["packages"]["sglang"] == meta["version"]
        and meta["engine"] == "sglang"
        and meta["device"] == "cpu"
        and meta["dtype"] == "bfloat16"
        and meta["attention_backend"] == "torch_native"
        and a["cached_tokens"] == b["prompt_tokens_details"]["cached_tokens"] == 0
        and a["prompt_tokens"] == 5
        and a["completion_tokens"] == reason["length"] == 16
        and reason["type"] == "length"
        and local["text"].strip()
        and web["answer"].strip()
        and (b["prompt_tokens"], b["completion_tokens"]) == (37, 29)
        and b["prompt_tokens"] + b["completion_tokens"] == b["total_tokens"],
        "Check the CPU settings or first responses.",
    )
    print(f"SGLang {meta['version']} CPU, {meta['dtype']}, {meta['attention_backend']}")
    print(f"{env['model']} on {env['platform']} {env['architecture']}")
    print(
        f"Offline completion, {a['prompt_tokens']} in, "
        f"{a['completion_tokens']} out, finish {reason['type']}"
    )
    print(fill(local["text"].strip(), width=75))
    print(f"HTTP chat, {b['prompt_tokens']} in, {b['completion_tokens']} out")
    print(fill(web["answer"], width=70))


def check_stream(row, prompt, hits):
    check(
        row["http"] == 200
        and row["finish"] == "length"
        and row["generated"] == 16
        and row["prompt"] == prompt
        and row["cached"] == hits
        and 0 < row["first_ms"] <= row["total_ms"]
        and row["text"].strip(),
        f"Unexpected response for {row.get('label', 'repeated prompt')}.",
    )


def prefix_run(folder, control=False):
    """Rebuild medians after validating the excluded warm-up too."""
    meta, rows = read(f"{folder}/metadata"), lines(f"{folder}/prefix")
    check(
        [r["label"] for r in rows] == LABELS and meta["control"] == control,
        f"Unexpected trial order or cache control in {folder}.",
    )
    fields = ["prompt", "cached", "first_ms", "total_ms"]
    if meta["engine"] == "sglang":
        check(
            meta["disable_radix_cache"] == control and meta["enable_cache_report"],
            f"Unexpected server flags in {folder}.",
        )
        fields.append("server_ttft_ms")
    for r in rows:
        label = r["label"]
        hits = 1024 if not control and label.endswith("-warm") else 0
        check_stream(r, expected_prompt(label), hits)
        if meta["engine"] == "sglang":
            d = r["deltas"]
            check(
                d["num_requests_total"] == d["time_to_first_token_seconds_count"] == 1
                and round(d["time_to_first_token_seconds_sum"] * 1000, 3)
                == r["server_ttft_ms"]
                and 0 < r["server_ttft_ms"] <= r["total_ms"]
                and d.get("cached_tokens_total", 0) == hits,
                f"Metric deltas disagree for {folder} {label}.",
            )
    summary = {
        case: medians([r for r in rows if r["label"].endswith("-" + case)], fields)
        for case in CASES
    }
    return meta, rows, summary


def scheduler(folder, rows, budget):
    """Find the unique contiguous run of all 21 prompts in the prefill log."""
    log = (DATA / folder / "server.log").read_text(encoding="utf-8")
    batches = [tuple(map(int, m)) for m in PREFILL.findall(log)]
    expected, trace = [], []
    check(budget == 512, "Unexpected prefill chunk size.")
    for row in rows:
        left = row["prompt"] - row["cached"]
        chunks = []
        while left:
            new = min(left, budget)
            left -= new
            reused = 0 if chunks else row["cached"]
            expected.append((1, new, reused, left))
            chunks.append({"new": new, "cached": reused, "pending": left})
        trace.append({"label": row["label"], "chunks": chunks})
    count = len(expected)
    check(
        sum(batches[i : i + count] == expected for i in range(len(batches))) == 1
        and trace == read(f"{folder}/scheduler-trace"),
        f"Prefill batches disagree with usage in {folder}.",
    )
    return count, trace


def match_plans(left, right):
    for key in ("prompt_plan_sha256", "tokenizer_sha256"):
        check(left[key] == right[key], f"Mismatch in {key}.")


def prefix():
    """Compare isolated first-token observations with two client clocks."""
    print("Five trials per row. Median times in ms.")
    print("cache  case          prompt  reused  fresh    TTFT   first   total")
    warm = []
    details = []
    for mode, folder in (("on", "mac3-online"), ("off", "mac3-control")):
        meta, rows, summary = prefix_run(folder, mode == "off")
        check(
            meta["engine"] == "sglang" and summary == read(f"{folder}/prefix-summary"),
            f"Unexpected engine or medians for {folder}.",
        )
        if mode == "on":
            baseline = meta
        else:
            changed = {k for k in baseline if baseline[k] != meta[k]}
            check(
                changed == {"observed_utc", "control", "disable_radix_cache"},
                "The control changed more than the cache flags and timestamp.",
            )
        count, trace = scheduler(folder, rows, meta["chunked_prefill_size"])
        warm.append(summary["warm"]["server_ttft_ms"])
        for case, r in summary.items():
            n, hits = r["prompt"], r["cached"]
            print(
                f"{mode:5}  {case:12} {n:7} {hits:7} {n - hits:6}"
                f" {r['server_ttft_ms']:7.0f} {r['first_ms']:7.0f} {r['total_ms']:7.0f}"
            )
        chunks = [" + ".join(str(c["new"]) for c in t["chunks"]) for t in trace[1:3]]
        details.append(
            f"{mode:3}  {count} batches. Cold {chunks[0]}, warm {chunks[1]}."
        )
        missing = [
            r["label"] for r in rows[1:] if "cached_tokens_total" not in r["deltas"]
        ]
        check(
            missing == (["01-cold"] if mode == "on" else LABELS[1:]),
            f"Unexpected missing cache counters in {folder}.",
        )
    print(f"Warm TTFT fell by {(warm[1] - warm[0]) / 1000:.2f} s between medians.")
    print("Batch counts include one warm-up. Chunks below are from trial one.")
    print(*details, sep="\n")
    print("The first cold reply reported zero hits. The counter was absent.")


def attention():
    """Check the row dimensions of the recorded synthetic attention call."""
    data = read("attention-shape")
    rows = data["examples"]
    check(
        [(r["prefix"], r["fresh"]) for r in rows] == [(0, 8), (1024, 8), (1032, 1)],
        "Unexpected attention examples.",
    )
    print(f"Synthetic CPU float32, SGLang {data['sglang']}, PyTorch {data['torch']}")
    print("prefix  input Q  SDPA Q  SDPA K  SDPA V  returned  max abs error")
    for row in rows:
        prefix, fresh = row["prefix"], row["fresh"]
        sdpa = row["sdpa"]
        q, k, v = (sdpa[name] for name in ("query", "key", "value"))
        check(
            row["input"] == row["returned"] == [fresh, 2, 16]
            and q == k == v == [1, 2, prefix + fresh, 16]
            and sdpa["causal"]
            and 0 <= row["max_abs_error"] <= 1e-5,
            f"Unexpected attention shape or recorded error at prefix {prefix}.",
        )
        print(
            f"{prefix:6} {fresh:8} {q[2]:7} {k[2]:7} {v[2]:7}"
            f" {row['returned'][0]:9} {row['max_abs_error']:14.2e}"
        )
    print("Counts are rows per head. The trace has no kernel timings.")


def pressure_runs():
    """Join each admission with its prefill, response usage and counter deltas."""
    plan, ref = read("pressure/plan"), read("pressure/pressure-summary")
    ids = plan["ids"]
    length = len(ids["A"])
    check(
        length == 96
        and set(ids) == set("ABC")
        and len({v[0] for v in ids.values()}) == 3
        and len({tuple(v[1:]) for v in ids.values()}) == 1
        and all(
            plan[k] == ref[k] for k in ("threads", "tokenizer_sha256", "started_utc")
        ),
        "Expected three prompts differing only at the first ID.",
    )
    pick = re.compile(
        r"Schedule prefill: #picked=1, #left-in-queue=0, #running=0, "
        r"#preempted=0, kv-free-tokens=(\d+), kv-evictable-tokens=(\d+)"
    )
    runs = {}
    for size in (256, 512):
        folder = f"pressure/{size}"
        cfg, calls = read(f"{folder}/configuration"), lines(f"{folder}/events")
        log = (DATA / folder / "server.log").read_text(encoding="utf-8")
        segments = re.split(
            r"^.*Cache flushed successfully!$", log, flags=re.MULTILINE
        )[1:]
        check(
            len(segments) == 2
            and len(calls) == 14
            and f"max_total_num_tokens={size}," in log
            and cfg["max_total_tokens"] == size
            and cfg["radix_eviction_policy"] == "lru"
            and cfg["page_size"] == cfg["max_running_requests"] == 1
            and not cfg["disable_radix_cache"]
            and cfg["enable_cache_report"],
            f"Check the {size}-slot configuration and resets.",
        )
        events = []
        for touched, segment in zip("AB", segments):
            other = "B" if touched == "A" else "A"
            order = "AB" + touched + "C" + touched + other * 2
            log_rows = segment.strip().splitlines()
            check(
                len(log_rows) == 2 * len(order),
                "Expected seven admissions and prefills.",
            )
            # Each distinct prompt fits in one leaf. Model recency for these IDs only.
            resident = []
            for i, key in enumerate(order):
                selection = pick.search(log_rows[2 * i])
                batch = PREFILL.search(log_rows[2 * i + 1])
                check(
                    selection and batch, "Expected a selection followed by a prefill."
                )
                free, eligible = map(int, selection.groups())
                count, fresh, hits, pending = map(int, batch.groups())
                protected = size - free - eligible
                deficit = max(0, fresh - free)
                r = calls[len(events)]
                d = r["delta"]
                freed = d.get("evicted_tokens_total")
                passes = d.get("eviction_duration_seconds_count")
                check(
                    (r["capacity"], r["touched"], r["key"], r["step"])
                    == (size, touched, key, i + 1)
                    and count == r["generated"] == d["num_requests_total"] == 1
                    and pending == 0
                    and r["finish"] == "length"
                    and free == size - length * len(resident)
                    and hits + fresh == r["prompt"] == length
                    and protected
                    == hits
                    == r["cached"]
                    == d.get("cached_tokens_total", 0)
                    and hits == (length - 1 if key in resident else 0)
                    and (freed or 0) == (length if deficit else 0)
                    and (passes or 0) == int(deficit > 0),
                    f"Pressure evidence differs at {size}, touch {touched}, step {i + 1}.",
                )
                if key in resident:
                    resident.remove(key)
                if deficit:
                    resident.pop(0)
                resident.append(key)
                events.append(
                    {
                        "touch": touched,
                        "step": i + 1,
                        "key": key,
                        "free_at_pick": free,
                        "evictable_at_pick": eligible,
                        "derived_protected": protected,
                        "cached": hits,
                        "fresh": fresh,
                        "deficit": deficit,
                        "evicted_delta": freed,
                        "eviction_pass_delta": passes,
                    }
                )
        run = {
            "config": cfg,
            "events": events,
            "cached": sum(e["cached"] for e in events),
            "fresh": sum(e["fresh"] for e in events),
            "positive_evictions": [
                e["evicted_delta"] for e in events if e["evicted_delta"]
            ],
        }
        check(run == ref["results"][str(size)], f"Pressure summary differs at {size}.")
        runs[size] = run
    return runs


def pressure():
    """Follow the first 256-slot sequence and distinguish absent counters."""
    rows = pressure_runs()[256]["events"][:7]
    print("256 slots. Free and evictable counts come from selection.")
    print("step  key  free  evictable  reused  fresh  shortfall  evicted")
    for r in rows:
        freed = r["evicted_delta"]
        label = "absent" if freed is None else f"{freed:g}"
        print(
            f"{r['step']:4}  {r['key']:3} {r['free_at_pick']:5} {r['evictable_at_pick']:10}"
            f" {r['cached']:7} {r['fresh']:6} {r['deficit']:10} {label:>8}"
        )
    print("Absent means the eviction counter had yet to appear.")


def capacity():
    """Change which prompt was touched and how many fit in the pool."""
    runs = pressure_runs()
    print("Reused positions in request order, one reset per sequence")
    for size, run in runs.items():
        for group in (run["events"][:7], run["events"][7:]):
            print(
                f"{size} slots   "
                + "  ".join(f"{r['key']} {r['cached']:2}" for r in group)
            )
    print("\nBoth sequences combined")
    print("slots  reused  fresh  eviction passes  positions evicted")
    for size, run in runs.items():
        evictions = run["positive_evictions"]
        counts = [
            r["eviction_pass_delta"]
            for r in run["events"]
            if r["eviction_pass_delta"] is not None
        ]
        recorded = any(r["evicted_delta"] is not None for r in run["events"])
        passes = f"{sum(counts):g}" if counts else "absent"
        freed = f"{sum(evictions):g}" if recorded else "absent"
        print(f"{size:5} {run['cached']:7} {run['fresh']:6} {passes:>16} {freed:>18}")
    print(
        f"Extra reuse at 512 slots = {runs[512]['cached'] - runs[256]['cached']} positions"
    )


def grade_object(row):
    """Test the raw reply, without stripping Markdown or repairing JSON."""
    try:
        obj = json.loads(row["text"])
    except json.JSONDecodeError:
        obj = None
    valid = (
        isinstance(obj, dict)
        and set(obj) == {"city", "country"}
        and all(isinstance(v, str) for v in obj.values())
    )
    correct = valid and (obj["city"].casefold(), obj["country"].casefold()) == (
        "paris",
        "france",
    )
    check(
        row["finish"] == "stop" and valid == row["valid"] and correct == row["correct"],
        "Recorded JSON grade disagrees with the reply.",
    )
    if row.get("mode") == "plain" or row.get("schema") is False:
        # Verify the separate claim about the contents without changing the grade.
        fenced = re.fullmatch(r"```json\n(.*)\n```", row["text"], re.DOTALL)
        check(
            fenced and json.loads(fenced[1]) == {"city": "Paris", "country": "France"},
            "Unexpected contents in the fenced reply.",
        )
    return obj


def schema():
    """Separate shape, factual correctness and reply time across two runs."""
    first = read("mac3-online/structure")
    plan, cfg = read("schema/plan"), read("schema/configuration")
    rows, ref = lines("schema/events"), read("schema/summary")
    contract = plan["schema"]
    check(
        plan["threads"] == 2
        and cfg["grammar_backend"] == "llguidance"
        and contract["type"] == "object"
        and not contract["additionalProperties"]
        and set(contract["required"]) == {"city", "country"}
        and contract["properties"]
        == {k: {"type": "string"} for k in contract["required"]},
        "Unexpected schema or timing setup.",
    )
    modes = ("plain", "schema")
    check(
        [(r["schema"], r["trial"]) for r in first]
        == [(mode, i) for mode in (False, True) for i in range(1, 4)],
        "Expected three initial replies per mode.",
    )
    for r in first:
        grade_object(r)
        check(
            r["structured_counter_delta"] == int(r["schema"]),
            "Unexpected counter delta.",
        )
    print("Initial chat run, raw replies")
    print("mode     valid  correct  structured counter increase")
    for i, mode in enumerate(modes):
        group = [r for r in first if r["schema"] == i]
        print(
            f"{mode:7} {sum(r['valid'] for r in group):5}/3"
            f" {sum(r['correct'] for r in group):6}/3"
            f" {sum(r['structured_counter_delta'] for r in group):28g}"
        )
    timing_run(rows, ref, "First timing run")
    repeat = Path(__file__).resolve().parents[1] / "examples/sglang/schema-repeat"
    repeat_plan = json.loads((repeat / "plan.json").read_text())
    check(
        {k: v for k, v in repeat_plan.items() if k != "started_utc"}
        == {k: v for k, v in plan.items() if k != "started_utc"}
        and json.loads((repeat / "configuration.json").read_text()) == cfg,
        "The two timing plans or server settings differ.",
    )
    timing_run(
        [json.loads(row) for row in (repeat / "events.jsonl").read_text().splitlines()],
        json.loads((repeat / "summary.json").read_text()),
        "Fresh environment",
    )


def timing_run(rows, ref, title):
    modes = ("plain", "schema")
    order = [("warmup", mode) for mode in modes]
    for i in range(1, 7):
        order.extend((str(i), mode) for mode in (modes if i % 2 else reversed(modes)))
    order.append(("control", "wrong-enums"))
    check([(r["group"], r["mode"]) for r in rows] == order, "Unexpected pair order.")
    for r in rows:
        grade_object(r)
        check(
            r["prompt"] == 47
            and r["cached"] == 0
            and r["ttft_count"] == 1
            and 0 < r["server_ttft_ms"] <= r["total_ms"]
            and (r["grammar_increase"] or 0) == int(r["mode"] != "plain"),
            f"Unexpected timing or reuse in group {r['group']}.",
        )
    print(f"\n{title}, six pairs, medians in ms")
    print("mode     valid  correct  output tokens  server TTFT  client total")
    for mode in modes:
        group = [r for r in rows[2:-1] if r["mode"] == mode]
        valid, correct = (
            sum(r["valid"] for r in group),
            sum(r["correct"] for r in group),
        )
        m = medians(group, ("prompt", "generated", "server_ttft_ms", "total_ms"))
        check(
            {"valid": valid, "correct_parsed": correct, "medians": m} == ref[mode]
            and all(r["generated"] == m["generated"] for r in group),
            f"Summary differs for {mode}.",
        )
        print(
            f"{mode:7} {valid:5}/6 {correct:6}/6 {m['generated']:14g}"
            f" {m['server_ttft_ms']:12.0f} {m['total_ms']:13.0f}"
        )
    control = rows[-1]
    obj = grade_object(control)
    check(
        obj == {"city": "Rome", "country": "Italy"}
        and control["matches_requested_enum"]
        and control["valid"]
        and not control["correct"],
        "Check the incorrect single-value enums.",
    )
    print(
        f"Forced values {obj['city']}, {obj['country']} passed the schema "
        "and failed the answer check."
    )


def workload(folder):
    """Recompute each eight-stream trial before aggregating by concurrency."""
    groups, replies = read(f"{folder}/workload"), lines(f"{folder}/workload")
    order = ((1, 2, 4), (2, 4, 1), (4, 1, 2))
    check(
        [(g["trial"], g["concurrency"]) for g in groups]
        == [(i, c) for i, levels in enumerate(order, 1) for c in levels]
        and len(replies) == 8 * len(groups),
        f"Unexpected trial order or stream count in {folder}.",
    )
    hits = 1032 if folder == "mac3-online" else 1024
    by_level = {c: ([], []) for c in (1, 2, 4)}
    for i, group in enumerate(groups):
        c, trial = group["concurrency"], group["trial"]
        batch = replies[8 * i : 8 * i + 8]
        for r in batch:
            check_stream(r, 1033, hits)
            check(
                (r["trial"], r["concurrency"]) == (trial, c), "Unexpected stream order."
            )
        tokens = sum(r["generated"] for r in batch)
        wall = group["wall_s"]
        check(
            group["success"] == len(batch)
            and tokens == group["output_tokens"]
            and wall > 0
            and round(tokens / wall, 2) == group["tokens_per_s"]
            and all(
                group[k] == median(r[k] for r in batch)
                for k in ("first_ms", "total_ms")
            ),
            f"Check {folder} trial {trial} with {c} in flight.",
        )
        trials, streams = by_level[c]
        trials.append(group)
        streams.extend(batch)
    return by_level


def comparison():
    """Match the shared-document probes, then compare repeated full prompts."""
    ref = read("comparison")
    print("Shared document, median client first text in ms")
    print("engine  version   cold  warm  early change  unrelated  warm hits")
    for engine, folder in SERVICES.items():
        meta, _, summary = prefix_run(folder)
        saved = ref[engine.lower()]
        match_plans(meta, ref["sglang"]["metadata"])
        check(
            meta["engine"] == engine.lower()
            and meta == saved["metadata"]
            and summary == saved["prefix_medians"],
            f"Check {engine} prefix measurements.",
        )
        times = [summary[case]["first_ms"] for case in CASES]
        print(
            f"{engine:6}  {meta['version']:7} {times[0]:6.0f} {times[1]:5.0f}"
            f" {times[2]:13.0f} {times[3]:10.0f} {summary['warm']['cached']:10}"
        )
    print("\nRepeated 1,033-token prompt, median of three trials of eight")
    print("engine  in flight  reused  fresh  first ms  full ms  output tokens/s")
    for engine, folder in SERVICES.items():
        saved = ref[engine.lower()]
        levels = workload(folder)
        replies = [r for _, batch in levels.values() for r in batch]
        counts = Counter(str(r["cached"]) for r in replies)
        check(
            len(replies) == saved["total_streams"]
            and sum(r["generated"] for r in replies) == saved["total_generated"]
            and counts == saved["cached_per_workload_request"],
            f"Check {engine} workload totals.",
        )
        for c, (trials, batch) in levels.items():
            m = medians(
                trials, ("success", "wall_s", "first_ms", "total_ms", "tokens_per_s")
            )
            check(
                m == saved["medians_of_three_trials"][str(c)],
                "Workload medians differ.",
            )
            hits = batch[0]["cached"]
            fresh = batch[0]["prompt"] - hits
            print(
                f"{engine:6} {c:10} {hits:7} {fresh:6} {m['first_ms']:9.0f}"
                f" {m['total_ms']:8.0f} {m['tokens_per_s']:16.2f}"
            )


def batches():
    """Count admissions of the repeated prompt independently of client concurrency."""
    folder = SERVICES["SGLang"]
    clients = [r for _, rows in workload(folder).values() for r in rows]
    lengths = {(r["prompt"], r["cached"]) for r in clients}
    check(len(lengths) == 1, "The repeat must have uniform prompt and hit lengths.")
    prompt, hits = lengths.pop()
    counts = Counter()
    log = (DATA / folder / "server.log").read_text(encoding="utf-8")
    for line in log.splitlines():
        match = PREFILL.search(line)
        if not match:
            continue
        size, fresh, reused, pending = map(int, match.groups())
        if size and fresh + reused == size * prompt and pending == 0:
            check(reused == size * hits, "The repeated prompt hit count changed.")
            counts[size, fresh, reused] += 1
    requests = sum(row[0] * count for row, count in counts.items())
    check(requests == len(clients), "Client and prefill totals differ.")
    print("sequences   fresh   cached   batches   requests")
    for (size, fresh, reused), count in sorted(counts.items()):
        print(f"{size:9} {fresh:7} {reused:8} {count:9} {size * count:10}")
    print(f"{sum(counts.values())} prefill batches, {requests} requests")


def grade_streams(trials, batch, first, full):
    """Grade the first standalone red or blue, only for the box question."""
    cases = []
    for i, r in enumerate(batch):
        color = re.search(r"\b(red|blue)\b", r["text"], re.IGNORECASE)
        label = color[0].lower() if color else "unscored"
        timely = r["first_ms"] <= first and r["total_ms"] <= full
        # workload() has already verified every stream's completion.
        cases.append(
            {
                "trial": r["trial"],
                "in_group": i % 8 + 1,
                "label": label,
                "success": True,
                "timely": timely,
                "qualifies": timely and label == "red",
                "answer": r["text"],
                "first_ms": r["first_ms"],
                "total_ms": r["total_ms"],
            }
        )
    elapsed = sum(t["wall_s"] for t in trials)
    useful = sum(case["qualifies"] for case in cases)
    rank = ceil(0.95 * len(batch))
    return {
        "cases": cases,
        "trials": len(trials),
        "requests": len(batch),
        "successful": len(batch),
        "labels": dict(Counter(case["label"] for case in cases)),
        "timely": sum(case["timely"] for case in cases),
        "qualified": useful,
        "sum_wall_seconds": round(elapsed, 4),
        "goodput_requests_per_s": round(useful / elapsed, 4),
        "p95_first_ms": sorted(r["first_ms"] for r in batch)[rank - 1],
        "p95_total_ms": sorted(r["total_ms"] for r in batch)[rank - 1],
        "median_tail_ms": round(
            median(r["total_ms"] - r["first_ms"] for r in batch), 3
        ),
    }


def streams():
    """Check deadlines, answer content, tail latency and useful requests/s."""
    ref = read("stream-audit")
    first, full = ref["first_ms"], ref["total_ms"]
    check((first, full) == (2000, 4000), "Unexpected retrospective deadlines.")
    print(f"First text by {first} ms, full by {full} ms, red before blue")
    print("24 complete streams per row. First and full p95, median tail in ms.")
    print("engine  clients  first  full  tail  on time  red  both  useful/s")
    for engine, folder in SERVICES.items():
        meta, saved = read(f"{folder}/metadata"), ref[engine.lower()]
        match_plans(meta, ref["sglang"])
        match_plans(meta, saved)
        check(
            meta["engine"] == saved["engine"] == engine.lower()
            and meta["version"] == saved["version"],
            f"Check {engine} stream metadata.",
        )
        for c, (trials, batch) in workload(folder).items():
            result = grade_streams(trials, batch, first, full)
            check(
                result == saved["by_concurrency"][str(c)],
                f"Check {engine} at {c} clients.",
            )
            print(
                f"{engine:6} {c:8} {result['p95_first_ms']:6.0f} {result['p95_total_ms']:5.0f}"
                f" {result['median_tail_ms']:5.0f} {result['timely']:8}"
                f" {result['labels'].get('red', 0):4} {result['qualified']:5}"
                f" {result['goodput_requests_per_s']:9.3f}"
            )
            if engine == "vLLM" and c == 4:
                blue = Counter(
                    r["trial"] for r in result["cases"] if r["label"] == "blue"
                )
                print(
                    "vLLM at four clients, blue first by trial",
                    *(blue[t] for t in (1, 2, 3)),
                )
                print(
                    f"{result['qualified']} useful replies / {result['sum_wall_seconds']:.4f} s"
                    f" = {result['goodput_requests_per_s']:.3f} requests/s"
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    views = {
        fn.__name__: fn
        for fn in (
            radix,
            requests,
            prefix,
            attention,
            comparison,
            batches,
            schema,
            pressure,
            capacity,
            streams,
        )
    }
    parser.add_argument("view", choices=views)
    args = parser.parse_args()
    try:
        views[args.view]()
    except (
        OSError,
        KeyError,
        IndexError,
        TypeError,
        ValueError,
        ZeroDivisionError,
    ) as error:
        parser.error(f"Could not read the saved evidence. {error}")
