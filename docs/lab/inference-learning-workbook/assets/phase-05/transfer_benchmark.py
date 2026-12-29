"""Recompute versus restoring real CPU prefix state, timed inside one worker."""
import argparse
from datetime import datetime, timezone
import gc
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import statistics
import tempfile
from time import perf_counter_ns

from transfer import CacheMiss, identity, load_model, validate_tensors
from safetensors.torch import load, save
import torch
from transformers import DynamicCache


def now():
    return perf_counter_ns()


def ms(start, end):
    return (end - start) / 1e6


def utc():
    return datetime.now(timezone.utc).isoformat()


def load_average():
    try:
        return list(os.getloadavg())
    except (OSError, AttributeError):
        return None


def second_group(key, prefix):
    return dict(key, prefix_ids=prefix, tensor_shape=[1, 3, len(prefix), 64])


def prefill(model, ids):
    return model(input_ids=ids, use_cache=True, logits_to_keep=1).past_key_values


def extract(cache):
    return {f"layer.{index}.{kind}": matrix.contiguous()
            for index, layer in enumerate(cache.layers)
            for kind, matrix in (("k", layer.keys), ("v", layer.values))}


def hydrate(model, tensors):
    cache = DynamicCache(config=model.config)
    for index in range(model.config.num_hidden_layers):
        cache.update(tensors[f"layer.{index}.k"], tensors[f"layer.{index}.v"], index)
    return cache


def sha(data):
    return hashlib.sha256(data).hexdigest()


def payload(tensors):
    return sum(matrix.numel() * matrix.element_size() for matrix in tensors.values())


def describe(series):
    return {"min": min(series), "median": statistics.median(series), "max": max(series)}


def check_logits(actual, expected, check_ids=True):
    torch.testing.assert_close(actual, expected, atol=2e-4, rtol=2e-4)
    if check_ids and int(actual.argmax()) != int(expected.argmax()):
        raise ValueError("Greedy tokens differ.")
    return float((actual - expected).abs().max())


def commit(model, prefix, key, directory):
    start = now()
    cache = prefill(model, prefix)
    computed = now()
    tensors = extract(cache)
    validate_tensors(tensors, key)
    data = save(tensors)
    manifest = json.dumps({"identity": key, "digest": sha(data)}).encode()
    serialized = now()
    (directory / "state.safetensors").write_bytes(data)
    (directory / "identity.json").write_bytes(manifest)
    done = now()
    return {"prefix_prefill_ms": ms(start, computed), "serialize_and_hash_ms": ms(computed, serialized),
            "buffered_file_write_ms": ms(serialized, done), "export_overhead_ms": ms(computed, done),
            "tensor_bytes": payload(tensors), "safetensors_bytes": len(data),
            "manifest_bytes": len(manifest), "bundle_bytes": len(data) + len(manifest)}


def lookup(directory, key):
    manifest = json.loads((directory / "identity.json").read_bytes())
    if manifest["identity"] != key:
        raise CacheMiss("prefix_or_identity_mismatch")
    return manifest["digest"]


def restored(model, suffix, key, directory):
    start = now()
    expected_checksum = lookup(directory, key)
    identified = now()
    blob = (directory / "state.safetensors").read_bytes()
    read = now()
    if sha(blob) != expected_checksum:
        raise CacheMiss("damaged_file")
    integrity = now()
    tensors = load(blob)
    validate_tensors(tensors, key)
    cache = hydrate(model, tensors)
    hydrated = now()
    before = cache.get_seq_length()
    result = model(input_ids=suffix, past_key_values=cache, use_cache=True, logits_to_keep=1)
    scores = result.logits[0, -1]
    first_id = int(scores.argmax())
    finished = now()
    if before != len(key["prefix_ids"]) or cache.get_seq_length() != before + suffix.shape[1]:
        raise RuntimeError("Restored positions disagree with the token trace.")
    return ({"identity_ms": ms(start, identified), "read_bytes_ms": ms(identified, read),
             "checksum_ms": ms(read, integrity), "deserialize_and_rebuild_ms": ms(integrity, hydrated),
             "restore_total_ms": ms(start, hydrated), "suffix_forward_ms": ms(hydrated, finished),
             "ready_ms": ms(start, finished), "first_id": first_id, "positions_before": before,
             "fresh_positions": suffix.shape[1], "positions_after": cache.get_seq_length()}, scores)


def recomputed(model, ids):
    start = now()
    result = model(input_ids=ids, use_cache=True, logits_to_keep=1)
    scores = result.logits[0, -1]
    first_id = int(scores.argmax())
    stop = now()
    return ({"ready_ms": ms(start, stop), "first_id": first_id,
             "fresh_positions": ids.shape[1], "positions_after": result.past_key_values.get_seq_length()},
            scores)


def identity_control(model, prefix, suffix, key, directory):
    wrong = prefix.clone()
    wrong[0, 1] = (int(prefix[0, 1]) + 1) % model.config.vocab_size
    other = second_group(key, wrong[0].tolist())
    try:
        lookup(directory, other)
    except CacheMiss as error:
        fallback, _ = recomputed(model, torch.cat((wrong, suffix), dim=-1))
        return {"changed_index": 1, "old_id": int(prefix[0, 1]), "new_id": int(wrong[0, 1]),
                "lookup": str(error), "tensor_file_read": False, "fallback": fallback}
    raise RuntimeError("The changed prefix should have missed.")


def check_continuation(model, tokenizer, ids, suffix, key, directory):
    # This check happens outside all timed regions and uses independent histories.
    blob = (directory / "state.safetensors").read_bytes()
    if sha(blob) != lookup(directory, key):
        raise CacheMiss("corrupt_before_validation")
    cache = hydrate(model, load(blob))
    fresh_ids, restored_ids, gaps = [], [], []
    current = suffix
    for _ in range(6):
        via_cache = model(input_ids=current, past_key_values=cache, use_cache=True, logits_to_keep=1)
        cache = via_cache.past_key_values
        full = torch.tensor([ids + fresh_ids])
        direct = model(input_ids=full, use_cache=False, logits_to_keep=1)
        a, b = via_cache.logits[0, -1], direct.logits[0, -1]
        gaps.append(check_logits(a, b))
        restored_ids.append(int(a.argmax()))
        fresh_ids.append(int(b.argmax()))
        if restored_ids[-1] == tokenizer.eos_token_id:
            break
        current = torch.tensor([[restored_ids[-1]]])
    return {"restored_ids": restored_ids, "full_ids": fresh_ids,
            "maximum_absolute_logit_gaps": gaps, "decoded": tokenizer.decode(fresh_ids)}


def summarize(n, rows):
    selected = [r for r in rows if r["prefix_length"] == n]
    median = lambda field: statistics.median(r["restored"][field] for r in selected)
    deltas = [r["paired_savings_ms"] for r in selected]
    return {"prefix_length": n, "pairs": len(selected), "reuse_faster_count": sum(d > 0 for d in deltas),
            "recompute_ms": describe([r["recomputed"]["ready_ms"] for r in selected]),
            "restored_ms": describe([r["restored"]["ready_ms"] for r in selected]),
            "paired_savings_ms": describe(deltas),
            "median_restore_breakdown_ms": {k: median(k) for k in
                ("identity_ms", "read_bytes_ms", "checksum_ms", "deserialize_and_rebuild_ms",
                 "restore_total_ms", "suffix_forward_ms")},
            "max_abs_logit_gap": max(r["max_abs_logit_gap"] for r in selected)}


@torch.inference_mode()
def run(phase3, directory, pairs):
    began = utc()
    start_load = load_average()
    t0 = now()
    basekey, tokenizer, _ = identity(phase3)
    t1 = now()
    model = load_model(phase3)
    t2 = now()
    lengths = [4, 32, 128, 512]
    source = "Each box holds a blue cube and a red ball. " * 100
    tokens = tokenizer.encode(source, add_special_tokens=False)
    suffix_text = "\nQuestion: What color is the cube?\nAnswer:"
    suffix_ids = tokenizer.encode(suffix_text, add_special_tokens=False)
    suffix = torch.tensor([suffix_ids])
    prep, observations = {}, []
    for n in lengths:
        prefix = tokens[:n]
        joined = prefix + suffix_ids
        if len(prefix) != n:
            raise ValueError("Insufficient source material.")
        where = directory / str(n)
        where.mkdir()
        key = second_group(basekey, prefix)
        setup = commit(model, torch.tensor([prefix]), key, where)
        if setup["tensor_bytes"] != 2 * 30 * n * 3 * 64 * 4:
            raise ValueError("Unexpected footprint.")
        full = torch.tensor([joined])
        miss = identity_control(model, torch.tensor([prefix]), suffix, key, where)
        gc.collect()
        # Both paths get two warmups for every length.
        for _ in range(2):
            _, a = restored(model, suffix, key, where)
            _, b = recomputed(model, full)
            check_logits(a, b)
        prep[n] = {"prefix_ids": prefix, "setup": setup, "miss": miss, "key": key,
                   "full": full, "directory": where}
    rng = random.Random(73)
    for repeat in range(pairs):
        shuffled = list(lengths)
        rng.shuffle(shuffled)
        for n in shuffled:
            data = prep[n]
            cold = lambda: recomputed(model, data["full"])
            hit = lambda: restored(model, suffix, data["key"], data["directory"])
            if (repeat + lengths.index(n)) % 2:
                order = "restore_first"
                r, a = hit()
                f, b = cold()
            else:
                order = "recompute_first"
                f, b = cold()
                r, a = hit()
            gap = check_logits(a, b)
            observations.append({"pair": repeat + 1, "prefix_length": n, "order": order,
                "recomputed": f, "restored": r, "paired_savings_ms": f["ready_ms"] - r["ready_ms"],
                "max_abs_logit_gap": gap, "greedy_equal": r["first_id"] == f["first_id"]})
    cases = []
    for n in lengths:
        d = prep[n]
        additional = check_continuation(model, tokenizer, d["full"][0].tolist(), suffix,
                                        d["key"], d["directory"])
        cases.append({"prefix_length": n, "prefix_ids": d["prefix_ids"], "setup": d["setup"],
                      "identity_miss": d["miss"], "six_token_check": additional,
                      "summary": summarize(n, observations)})
    return {"scope": "Single CPU model, real local file reads after warmup, no engine, GPU or network.",
            "started_utc": began, "ended_utc": utc(), "host_load_avg_before": start_load,
            "host_load_avg_after": load_average(), "platform": platform.system(),
            "machine": platform.machine(), "python": platform.python_version(),
            "environment": {k: v for k, v in basekey.items() if k not in ("prefix_ids", "tensor_shape")},
            "threads": torch.get_num_threads(), "identity_once_ms": ms(t0, t1),
            "model_load_once_ms": ms(t1, t2), "warmups_per_path_per_length": 2, "repeat_pairs": pairs,
            "order_seed": 73, "suffix_text": suffix_text, "suffix_ids": suffix_ids,
            "logit_tolerance_atol_and_rtol": 2e-4, "cases": cases, "trials": observations}


if __name__ == "__main__":
    arguments = argparse.ArgumentParser(description=__doc__)
    arguments.add_argument("--phase3", type=Path, required=True)
    arguments.add_argument("--out", type=Path, required=True)
    arguments.add_argument("--pairs", type=int, choices=(4, 8, 12), default=8)
    args = arguments.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    filename = args.out / "transfer-benchmark.json"
    if filename.exists():
        arguments.error("Choose a fresh output directory.")
    with tempfile.TemporaryDirectory(dir=args.out) as tmp:
        report = run(args.phase3, Path(tmp), args.pairs)
    with filename.open("x") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print("prefix   bundle bytes  recompute ms  restore+suffix ms  paired saving ms  wins")
    for case in report["cases"]:
        item = case["summary"]
        print("%6d %14d %13.2f %18.2f %17.2f %3d/%d" % (case["prefix_length"],
              case["setup"]["bundle_bytes"], item["recompute_ms"]["median"],
              item["restored_ms"]["median"], item["paired_savings_ms"]["median"],
              item["reuse_faster_count"], item["pairs"]))
    print("Saved", filename.name)
