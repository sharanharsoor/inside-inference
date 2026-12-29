"""Measure the effect of changing only the serialized CPU prefix representation."""
import argparse
import itertools
import json
import os
from pathlib import Path
import platform
import random
import statistics
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase-05"))
from transfer import identity, load_model, validate_tensors
from transfer_benchmark import (describe, extract, hydrate, load_average, ms, now, payload,
                                prefill, second_group, sha, utc)
from safetensors.torch import load, save
import torch


FORMATS = ("float32", "float16", "int8")
FACTS = {
    "cube": "blue", "ball": "red", "book": "green", "cup": "yellow",
    "pen": "black", "chair": "white", "jacket": "orange", "key": "purple",
}


def prompts(tokenizer):
    system = ("Answer from this inventory. Reply with only the single color word. "
              "Each object has exactly one color. " +
              " ".join(f"The {obj} is {color}." for obj, color in FACTS.items()))
    requests = []
    for obj in ("cube", "chair", "jacket", "ball"):
        question = f"What color is the {obj}?"
        ids = tokenizer.apply_chat_template([{"role": "system", "content": system},
                                             {"role": "user", "content": question}],
                                            tokenize=True, add_generation_prompt=True,
                                            return_dict=False)
        requests.append({"object": obj, "expected": FACTS[obj], "question": question, "ids": ids})
    shared = os.path.commonprefix([row["ids"] for row in requests])
    if not shared or any(len(row["ids"]) <= len(shared) for row in requests):
        raise RuntimeError("Each prompt needs a common prefix and a nonempty suffix.")
    for row in requests:
        row["suffix"] = row["ids"][len(shared):]
    return system, shared, requests


def encode(tensors, kind):
    if kind == "float32":
        return tensors
    if kind == "float16":
        return {name: tensor.half() for name, tensor in tensors.items()}
    if kind != "int8":
        raise ValueError(kind)
    # One float32 scale per 64-coordinate vector for K and V independently.
    compressed = {}
    for name, tensor in tensors.items():
        scale = tensor.abs().amax(dim=-1, keepdim=True) / 127
        scale = torch.where(scale > 0, scale, 1.0)
        compressed[name] = (tensor / scale).round().clamp(-127, 127).to(torch.int8)
        compressed[name + ".scale"] = scale
    return compressed


def decode(stored, kind):
    if kind == "float32":
        return stored
    if kind == "float16":
        return {name: value.float() for name, value in stored.items()}
    if kind != "int8":
        raise ValueError(kind)
    return {name: value.float() * stored[name + ".scale"]
            for name, value in stored.items() if not name.endswith(".scale")}


def stage(directory, kind, tensors, identity_key):
    began = now()
    packed = encode(tensors, kind)
    coded = now()
    data = save(packed)
    meta = json.dumps({"identity": identity_key, "format": kind, "digest": sha(data)}).encode()
    (directory / (kind + ".safetensors")).write_bytes(data)
    (directory / (kind + ".json")).write_bytes(meta)
    saved = now()
    reconstructed = decode(packed, kind)
    validate_tensors(reconstructed, identity_key)
    return {"tensor_bytes": payload(packed), "file_bytes": len(data), "manifest_bytes": len(meta),
            "encode_once_ms": ms(began, coded), "export_once_ms": ms(began, saved),
            "max_abs_tensor_gap": max(float((v - reconstructed[k]).abs().max()) for k, v in tensors.items())}


def measure(directory, model, tokenizer, key, kind, suffix):
    began = now()
    manifest = json.loads((directory / (kind + ".json")).read_bytes())
    if manifest["format"] != kind or manifest["identity"] != key:
        raise RuntimeError("Bundle identity mismatch.")
    blob = (directory / (kind + ".safetensors")).read_bytes()
    if manifest["digest"] != sha(blob):
        raise RuntimeError("Bundle integrity check failed.")
    packed = load(blob)
    read = now()
    tensors = decode(packed, kind)
    converted = now()
    validate_tensors(tensors, key)
    cache = hydrate(model, tensors)
    # Release temporary copies before generating, regardless of representation.
    del tensors, packed, blob
    ready = now()
    current = suffix
    generated = []
    first_distribution = None
    for _ in range(6):
        result = model(input_ids=current, past_key_values=cache, use_cache=True, logits_to_keep=1)
        cache = result.past_key_values
        logits = result.logits[0, -1]
        selected = int(logits.argmax())
        generated.append(selected)
        if len(generated) == 1:
            first = now()
            first_distribution = logits
        if selected == tokenizer.eos_token_id:
            break
        current = torch.tensor([[selected]])
    finish = now()
    text = tokenizer.decode(generated, skip_special_tokens=True)
    return {"emitted_ids": generated, "generated_text": text,
            "ended_eos": generated[-1] == tokenizer.eos_token_id, "tokens": len(generated),
            "read_verify_load_ms": ms(began, read), "cast_or_dequantize_ms": ms(read, converted),
            "restore_ms": ms(began, ready), "first_id_ms": ms(began, first),
            "full_ms": ms(began, finish)}, first_distribution.softmax(-1)


def summary(rows, comparison):
    return {"measured_requests": len(rows),
            "exact_color_count_in_four_cases": sum(row["exact_color"] for row in comparison),
            "same_ids_as_fp32_count_in_four_cases": sum(row["same_ids_as_fp32"] for row in comparison),
            "largest_first_distribution_tv": max(row["first_distribution_tv"] for row in comparison),
            "timing_ms": {name: describe([row[name] for row in rows])
                          for name in ("read_verify_load_ms", "cast_or_dequantize_ms", "restore_ms",
                                       "first_id_ms", "full_ms")},
            "emitted_id_count": sum(row["tokens"] for row in rows),
            "sequential_ids_per_timed_second": 1000 * sum(row["tokens"] for row in rows) /
                                               sum(row["full_ms"] for row in rows)}


@torch.inference_mode()
def run(phase3, directory):
    started = utc()
    load_start = load_average()
    start = now()
    key, tokenizer, _ = identity(phase3)
    tokenizer_ready = now()
    model = load_model(phase3)
    loaded = now()
    system, prefix, inputs = prompts(tokenizer)
    key = second_group(key, prefix)
    before_first = now()
    original = prefill(model, torch.tensor([prefix]))
    first_forward = now()
    tensors = extract(original)
    sizes = {kind: stage(directory, kind, tensors, key) for kind in FORMATS}
    del original, tensors
    suffixes = {row["object"]: torch.tensor([row["suffix"]]) for row in inputs}
    records = []
    quality = {kind: [] for kind in FORMATS}
    for row in inputs:
        name = row["object"]
        # The full prompt independently validates the lossless first prediction.
        dense = model(input_ids=torch.tensor([row["ids"]]), use_cache=False, logits_to_keep=1)
        full_probs = dense.logits[0, -1].softmax(-1)
        for kind in FORMATS:
            result, probs = measure(directory, model, tokenizer, key, kind, suffixes[name])
            if kind == "float32":
                reference, reference_probs = result, probs
                torch.testing.assert_close(probs, full_probs, atol=1e-4, rtol=1e-4)
                if int(probs.argmax()) != int(full_probs.argmax()):
                    raise RuntimeError("Lossless restore changed the greedy winner.")
            result.update(object=name, expected=row["expected"],
                          exact_color=result["generated_text"].strip().casefold() == row["expected"],
                          same_ids_as_fp32=result["emitted_ids"] == reference["emitted_ids"],
                          first_distribution_tv=float((probs - reference_probs).abs().sum() / 2))
            quality[kind].append(result)
    # Each ordering occurs once for each prompt. The case order is shuffled
    # across the six rounds with a fixed seed. These rows alone are timed trials.
    rng = random.Random(117)
    for repeat, order in enumerate(itertools.permutations(FORMATS), 1):
        cases = list(range(len(inputs)))
        rng.shuffle(cases)
        for index in cases:
            name = inputs[index]["object"]
            for position, kind in enumerate(order, 1):
                item, _ = measure(directory, model, tokenizer, key, kind, suffixes[name])
                if item["emitted_ids"] != quality[kind][index]["emitted_ids"]:
                    raise RuntimeError("The greedy result changed between trials.")
                records.append(dict(item, trial=repeat, position=position, object=name, format=kind))
    return {"scope": "Local CPU prompt KV on disk. All computation and restored cache storage are float32.",
            "started_utc": started, "ended_utc": utc(), "host_load_avg_before": load_start,
            "host_load_avg_after": load_average(), "platform": platform.system(), "machine": platform.machine(),
            "python": platform.python_version(), "threads": torch.get_num_threads(),
            "environment": key, "prefix_length": len(prefix), "system": system, "inputs": inputs,
            "max_new_tokens": 6, "unmeasured_warmup_count_per_prompt_and_format": 1,
            "load_tokenizer_and_check_identity_ms": ms(start, tokenizer_ready),
            "load_model_once_ms": ms(tokenizer_ready, loaded),
            "first_prefix_prefill_ms": ms(before_first, first_forward),
            "storage": sizes, "quality_warmups": quality, "trials": records,
            "summary": {k: summary([r for r in records if r["format"] == k], quality[k]) for k in FORMATS}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase3", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    output = args.out / "kv-precision.json"
    if output.exists():
        parser.error("Choose a fresh evidence directory.")
    with tempfile.TemporaryDirectory(dir=args.out) as tmp:
        report = run(args.phase3, Path(tmp))
    with output.open("x") as stream:
        json.dump(report, stream, allow_nan=False, indent=2)
        stream.write("\n")
    print("Shared prefix positions", report["prefix_length"])
    print("format   tensor bytes   first ID ms   full ms   exact colors   equal IDs")
    for name, stats in report["summary"].items():
        timing = stats["timing_ms"]
        print("%-8s %12d %13.2f %9.2f %9d/4 %10d/4" % (name, report["storage"][name]["tensor_bytes"],
              timing["first_id_ms"]["median"], timing["full_ms"]["median"],
              stats["exact_color_count_in_four_cases"], stats["same_ids_as_fp32_count_in_four_cases"]))
    print("Saved", output.name)
