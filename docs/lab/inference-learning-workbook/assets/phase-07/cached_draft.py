"""Measure greedy versus n-gram verification with a real, cropped CPU DynamicCache."""
import argparse
import json
from pathlib import Path
import platform
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase-05"))
from transfer import identity, load_model
from transfer_benchmark import describe, load_average, ms, now, utc
from verification import propose, verify_greedy
import torch
from transformers import DynamicCache


def generate(model, prefix, eos, limit, draft_count):
    # Invariant before a step: cache holds all committed positions except for the
    # last pending token. The first step consumes the complete prompt.
    began = now()
    cache = DynamicCache(config=model.config)
    ids, trace = [], []
    total_proposals, total_kept = 0, 0
    while len(ids) < limit:
        known = prefix + ids
        old = cache.get_seq_length()
        if ids and old != len(known) - 1:
            raise ValueError("Incorrect cache length at the start of a step.")
        before_lookup = now()
        available = min(draft_count, limit - len(ids) - 1)
        draft = propose(known, available) if available else []
        if eos in draft:
            draft = draft[:draft.index(eos)]
        after_lookup = now()
        fresh = known[old:] + draft
        result = model(input_ids=torch.tensor([fresh]), past_key_values=cache,
                       use_cache=True, logits_to_keep=len(draft) + 1)
        cache = result.past_key_values
        target = result.logits[0].argmax(-1).tolist()
        after_target = now()
        emitted, kept, action = verify_greedy(draft, target)
        ids.extend(emitted)
        tentative = cache.get_seq_length()
        if tentative != len(known) + len(draft):
            raise ValueError("The target computed an unexpected number of positions.")
        # A wrong proposed token, and every token after it, must leave the cache.
        wanted = len(known) + kept
        if tentative > wanted:
            cache.crop(wanted - tentative)
        after_commit = now()
        if not trace:
            first = after_commit
        final = cache.get_seq_length()
        if final != len(prefix) + len(ids) - 1:
            raise ValueError("The corrected or bonus ID must remain pending.")
        trace.append({"before": old, "fresh": len(fresh), "draft": draft, "kept": kept,
                      "action": action, "emitted": emitted, "tentative": tentative,
                      "after": final, "discarded": tentative - final,
                      "lookup_ms": ms(before_lookup, after_lookup),
                      "target_and_argmax_ms": ms(after_lookup, after_target),
                      "verify_and_crop_ms": ms(after_target, after_commit)})
        total_proposals += len(draft)
        total_kept += kept
        if ids[-1] == eos:
            break
    end = now()
    return {"ids": ids, "calls": len(trace), "proposed": total_proposals, "accepted": total_kept,
            "new_positions": sum(t["fresh"] for t in trace),
            "discarded_positions": sum(t["discarded"] for t in trace),
            "peak_live_positions": max(t["tentative"] for t in trace),
            "peak_logical_kv_bytes": max(t["tentative"] for t in trace) * 46080,
            "lookup_ms": sum(t["lookup_ms"] for t in trace),
            "forward_and_argmax_ms": sum(t["target_and_argmax_ms"] for t in trace),
            "verify_and_crop_ms": sum(t["verify_and_crop_ms"] for t in trace),
            "first_ms": ms(began, first), "full_ms": ms(began, end), "trace": trace}


def stats(rows):
    fields = ("lookup_ms", "forward_and_argmax_ms", "verify_and_crop_ms", "first_ms", "full_ms")
    output = {field: describe([row[field] for row in rows]) for field in fields}
    output.update({name: rows[0][name] for name in ("calls", "proposed", "accepted",
                   "new_positions", "discarded_positions", "peak_live_positions", "peak_logical_kv_bytes")})
    output["ids_per_timed_second"] = 1000 * sum(len(r["ids"]) for r in rows) / sum(r["full_ms"] for r in rows)
    return output


@torch.inference_mode()
def run(phase3, source):
    started, load_before = utc(), load_average()
    key, tokenizer, _ = identity(phase3)
    model = load_model(phase3)
    prior = json.loads(source.read_text())
    cases = []
    for sample in prior["greedy"]:
        encoded = tokenizer.apply_chat_template([{"role": "user", "content": sample["prompt"]}],
                         tokenize=True, add_generation_prompt=True, return_dict=False)
        cases.append({"prompt": sample["prompt"], "prefix": encoded, "expected": sample["baseline"]["ids"],
                      "trials": []})
    for trial in range(7):
        for i, case in enumerate(cases):
            order = [("ordinary", 0), ("draft", 4)]
            if (trial + i) % 2:
                order.reverse()
            row = {"pair": trial, "first": order[0][0]}
            for name, width in order:
                result = generate(model, case["prefix"], tokenizer.eos_token_id, 16, width)
                if result["ids"] != case["expected"]:
                    raise RuntimeError("Generated IDs differ from the full-prefix reference.")
                row[name] = result
            row["paired_savings_ms"] = row["ordinary"]["full_ms"] - row["draft"]["full_ms"]
            if trial:
                case["trials"].append(row)
            else:
                case["warmup"] = row
    for case in cases:
        rows = case["trials"]
        case["summary"] = {k: stats([r[k] for r in rows]) for k in ("ordinary", "draft")}
        case["summary"]["paired_savings_ms"] = describe([t["paired_savings_ms"] for t in rows])
        case["summary"]["draft_faster_in_pairs"] = sum(t["paired_savings_ms"] > 0 for t in rows)
        case["text"] = tokenizer.decode(case["expected"])
    return {"scope": "Sequential CPU inference, native Transformers DynamicCache, greedy n-gram lookup.",
            "started_utc": started, "ended_utc": utc(), "load_average_before": load_before,
            "load_average_after": load_average(), "python": platform.python_version(),
            "machine": platform.machine(), "threads": torch.get_num_threads(),
            "identity": {k: v for k, v in key.items() if k not in ("prefix_ids", "tensor_shape")},
            "all_match_full_prefix_reference": True, "max_new_ids": 16,
            "warmup_pairs_per_prompt": 1, "measured_pairs_per_prompt": 6, "cases": cases}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase3", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    output = args.out / "cached-draft.json"
    if output.exists():
        parser.error("Choose a fresh directory.")
    evidence = run(args.phase3, args.reference)
    with output.open("x") as stream:
        json.dump(evidence, stream, indent=2, allow_nan=False)
        stream.write("\n")
    for case in evidence["cases"]:
        s = case["summary"]
        print(case["prompt"])
        print("Median ordinary and draft milliseconds", round(s["ordinary"]["full_ms"]["median"],2),
              round(s["draft"]["full_ms"]["median"],2), "draft wins", s["draft_faster_in_pairs"], "of 6")
    print("Saved", output.name)
