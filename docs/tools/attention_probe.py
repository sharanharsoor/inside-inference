"""Inspect the first group of heads, then give SmolLM2 its thirteenth call."""

import argparse
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

ARCHIVE = Path(__file__).resolve().parents[1] / "lab/inference-results/phase03"
WEIGHT_SHA256 = "5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c"
TOLERANCE = 1e-5


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise SystemExit(message)


def compare_heads(torch, tensors, output):
    """Call two has a single unpadded query. Every position is visible."""
    layer = output.past_key_values.layers[0]
    # Heads 0, 1 and 2 share KV head 0. Its cached keys already have RoPE.
    keys, values = layer.keys[0, 0], layer.values[0, 0]
    q = tensors["q"][0, 0].view(9, 64)[:3]
    # q_proj returned unrotated queries. Rotate using this position's angles.
    cos, sin = tensors["angles"]
    first, second = q.chunk(2, dim=-1)
    queries = q * cos[0, 0] + torch.cat((-second, first), -1) * sin[0, 0]
    dots = queries @ keys.T
    weights = (dots / math.sqrt(keys.shape[-1])).softmax(dim=-1)
    mixed = weights @ values

    # Compare all 3 x 39 weights and all 3 x 64 coordinates before o_proj.
    actual_weights = output.attentions[0][0, :3, 0, :]
    actual_mix = tensors["pre_projection"][0, 0].view(9, 64)[:3]
    torch.testing.assert_close(weights, actual_weights, rtol=0, atol=TOLERANCE)
    torch.testing.assert_close(mixed, actual_mix, rtol=0, atol=TOLERANCE)

    # Enough evidence to redo one coordinate of each mixture without PyTorch.
    return {
        "layer": 0,
        "kv_head": 0,
        "head_width": keys.shape[-1],
        "visible_positions": keys.shape[0],
        "value_coordinate_0": values[:, 0].tolist(),
        "query_heads": [
            {
                "head": h,
                "dots": dots[h].tolist(),
                "observed_weights": actual_weights[h].tolist(),
                "calculated_coordinate_0": mixed[h, 0].item(),
                "observed_coordinate_0": actual_mix[h, 0].item(),
            }
            for h in range(3)
        ],
        "max_weight_error": (weights - actual_weights).abs().max().item(),
        "max_mix_error": (mixed - actual_mix).abs().max().item(),
    }


def measure(lab):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(4)
    model_dir = lab.expanduser().resolve() / "model"
    digest = hashlib.sha256()
    with (model_dir / "model.safetensors").open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    require(digest.hexdigest() == WEIGHT_SHA256, "Use the Chapter 3 SmolLM2 weights.")
    prompt = load(ARCHIVE / "tokenization.json")
    tokenizer = AutoTokenizer.from_pretrained(
        model_dir, local_files_only=True, trust_remote_code=False
    )
    fresh = tokenizer.apply_chat_template(
        prompt["messages"],
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=False,
    )
    require(fresh[0].tolist() == prompt["chat_ids"], "Prompt token IDs changed.")
    model = (
        AutoModelForCausalLM.from_pretrained(
            model_dir,
            local_files_only=True,
            trust_remote_code=False,
            dtype=torch.float32,
            attn_implementation="eager",
        )
        .to("cpu")
        .eval()
    )
    attn = model.model.layers[0].self_attn
    captured = {}

    def record(name):
        def hook(module, args, result):
            captured[name] = result

        return hook

    def before_projection(module, args):
        captured["pre_projection"] = args[0].clone()

    cache = None
    calls = []
    with torch.inference_mode():
        for call in range(1, 14):
            prior = 0 if cache is None else int(cache.get_seq_length())
            if call == 2:
                hooks = [
                    model.model.rotary_emb.register_forward_hook(record("angles")),
                    attn.q_proj.register_forward_hook(record("q")),
                    attn.o_proj.register_forward_pre_hook(before_projection),
                ]
            try:
                result = model(
                    input_ids=fresh,
                    past_key_values=cache,
                    use_cache=True,
                    attention_mask=torch.ones(
                        (1, prior + fresh.shape[1]), dtype=torch.long
                    ),
                    output_attentions=call == 2,
                )
            finally:
                if call == 2:
                    for hook in hooks:
                        hook.remove()
            cache = result.past_key_values
            if call == 1:
                # Clone now. The next step mutates the cache object in place.
                prefill = [
                    (layer.keys.clone(), layer.values.clone()) for layer in cache.layers
                ]
            if call == 2:
                retained = sum(
                    torch.equal(k, layer.keys[:, :, :prior, :])
                    and torch.equal(v, layer.values[:, :, :prior, :])
                    for (k, v), layer in zip(prefill, cache.layers)
                )
                group = compare_heads(torch, captured, result)
                del prefill
            selected = result.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            calls.append(
                {
                    "call": call,
                    "cache_before": prior,
                    "input_ids": fresh[0].tolist(),
                    "cache_after": int(cache.get_seq_length()),
                    "selected_id": selected.item(),
                    "selected_text": tokenizer.decode(selected[0]),
                }
            )
            fresh = selected
    return {
        "observed_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": prompt["model_id"],
        "revision": prompt["revision"],
        "weights_sha256": digest.hexdigest(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "device": "cpu",
        "dtype": "torch.float32",
        "attention": "eager",
        "layers": len(cache.layers),
        "layers_with_unchanged_prefix_on_call_2": retained,
        "call_2": group,
        "calls": calls,
    }


def report(data):
    prompt = load(ARCHIVE / "tokenization.json")
    previous = load(ARCHIVE / "kv-decode-comparison.json")
    full = load(ARCHIVE / "greedy-decode.json")
    calls = data["calls"]
    require(
        data["weights_sha256"] == WEIGHT_SHA256
        and data["revision"] == prompt["revision"],
        "Unexpected checkpoint.",
    )
    require(
        len(calls) == 13
        and [r["selected_id"] for r in calls[:12]] == previous["generated_token_ids"],
        "The first twelve choices differ from the original run.",
    )
    require(
        full["use_cache"] is False
        and [(r["selected_id"], r["selected_text"]) for r in calls]
        == [
            (r["selected_token_id"], r["selected_token_text"])
            for r in full["steps"][:13]
        ],
        "A selection differs from the longer uncached experiment.",
    )
    prior, inputs = 0, prompt["chat_ids"]
    for step, row in enumerate(calls, 1):
        require(
            row["call"] == step
            and row["input_ids"] == inputs
            and row["cache_before"] == prior
            and row["cache_after"] == prior + len(inputs),
            "Discontinuous cache trace.",
        )
        prior, inputs = row["cache_after"], [row["selected_id"]]

    layers = data["layers"]
    same = data["layers_with_unchanged_prefix_on_call_2"]
    require(same == layers == 30, "Cached prompt entries changed.")
    print(
        f"Call 2 reads {calls[0]['selected_text']!r}. Prompt K and V unchanged in {same}/{layers} layers."
    )
    group = data["call_2"]
    width = group["head_width"]
    values = group["value_coordinate_0"]
    length = calls[1]["cache_after"]
    require(
        group["layer"] == group["kv_head"] == 0
        and width == 64
        and len(values) == group["visible_positions"] == length
        and [r["head"] for r in group["query_heads"]] == [0, 1, 2],
        "Unexpected attention layout.",
    )
    print(f"Layer 0, KV head 0, all {length} positions visible.")
    print("Head   Dot at A    / 8   Weight at A    Mix[0]   Observed[0]")
    for h in group["query_heads"]:
        logits = [d / math.sqrt(width) for d in h["dots"]]
        peak = max(logits)
        exps = [math.exp(score - peak) for score in logits]
        total = sum(exps)
        weights = [v / total for v in exps]
        mix = sum(w * v for w, v in zip(weights, values))
        require(
            len(weights) == len(h["observed_weights"]) == length
            and all(
                abs(w - obs) <= TOLERANCE
                for w, obs in zip(weights, h["observed_weights"])
            )
            and all(
                abs(mix - h[k]) <= TOLERANCE
                for k in ("calculated_coordinate_0", "observed_coordinate_0")
            ),
            "Offline reconstruction differs from the saved head.",
        )
        print(
            f"{h['head']:>4}  {h['dots'][-1]:>9.3f} {logits[-1]:>7.3f} {weights[-1]:>13.6f}"
            f" {mix:>10.6f} {h['observed_coordinate_0']:>13.6f}"
        )
    require(
        all(0 <= group[k] <= TOLERANCE for k in ("max_weight_error", "max_mix_error")),
        "Attention mismatch.",
    )
    print(
        f"Max absolute error across 3 x {width} coordinates: {group['max_mix_error']:.2e}"
    )
    print("\nCall  Fed in   Cache before -> after   Chosen    Text length")
    for i in [0, 1, 11, 12]:
        row = calls[i]
        fresh = "prompt" if i == 0 else repr(calls[i - 1]["selected_text"])
        after = row["cache_after"]
        print(
            f"{i + 1:>4}  {fresh:<9}{row['cache_before']:>10} -> {after:<7}"
            f"{row['selected_text']!r:<10}{after + 1:>9}"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    run = sub.add_parser("run", help="CPU model with local weights")
    run.add_argument("--lab", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    sub.add_parser("read", help="Recompute from a recorded run").add_argument(
        "path", type=Path
    )
    args = parser.parse_args()
    if args.mode == "read":
        report(load(args.path))
        return
    if args.output.exists():
        parser.error("Choose a new output path.")
    data = measure(args.lab)
    report(data)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(data, file, indent=2)
        file.write("\n")


if __name__ == "__main__":
    main()
