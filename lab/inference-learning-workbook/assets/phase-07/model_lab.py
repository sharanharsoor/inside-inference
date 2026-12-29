"""Run the Phase 7 exercises with one local SmolLM2 checkpoint on CPU."""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb
from verification import decode, probability_check


def tiled_row(q, keys, values, tile):
    """Online softmax for the final query. The full prompted prefix is visible."""
    running_max = float("-inf")
    denominator = 0.0
    numerator = torch.zeros_like(q)
    trace = []
    for start in range(0, len(keys), tile):
        k = keys[start:start + tile]
        v = values[start:start + tile]
        scores = k @ q * (q.numel() ** -0.5)
        new_max = max(running_max, float(scores.max()))
        old_scale = torch.exp(q.new_tensor(running_max - new_max))
        weights = torch.exp(scores - new_max)
        numerator = old_scale * numerator + weights @ v
        denominator = old_scale * denominator + weights.sum()
        running_max = new_max
        trace.append({"start": start, "tokens": len(k), "running_max": running_max,
                      "rescaled_denominator": float(denominator)})
    return numerator / denominator, trace


def max_error(actual, expected):
    return (actual - expected).abs().max().item()


def attention(model, ids):
    layer = model.model.layers[0]
    attn = layer.self_attn
    d = attn.head_dim
    # Keep the input to the output projection as our independent reference.
    captured = {}

    def before_projection(module, inputs):
        captured["heads"] = inputs[0].clone()

    hook = attn.o_proj.register_forward_pre_hook(before_projection)
    try:
        result = model(input_ids=ids, use_cache=True, output_attentions=True)
    finally:
        hook.remove()
    hidden = layer.input_layernorm(model.model.embed_tokens(ids))
    positions = torch.arange(ids.shape[1])[None, :]
    cos, sin = model.model.rotary_emb(hidden, positions)
    q = attn.q_proj(hidden)[..., :d].unsqueeze(1)
    k = attn.k_proj(hidden)[..., :d].unsqueeze(1)
    q, k = apply_rotary_pos_emb(q, k, cos, sin)
    first = result.past_key_values.layers[0]
    torch.testing.assert_close(k, first.keys[:, :1])
    q, k, v = q[0, 0, -1], first.keys[0, 0], first.values[0, 0]
    probabilities = torch.softmax((k @ q) * attn.scaling, dim=0)
    via_full = probabilities @ v
    reference = captured["heads"][0, -1, :d]
    torch.testing.assert_close(probabilities, result.attentions[0][0, 0, -1])
    torch.testing.assert_close(via_full, reference)
    rows = []
    for tile in (1, 8, 16, 38):
        value, trace = tiled_row(q, k, v, tile)
        torch.testing.assert_close(value, reference, atol=1e-5, rtol=1e-5)
        rows.append({"tile": tile, "steps": len(trace),
                     "max_error_vs_eager": max_error(value, reference),
                     "trace": trace if tile == 8 else None})

    # Simulate three feature shards of W_o. No communication takes place.
    x, w = captured["heads"][0], attn.o_proj.weight
    if attn.o_proj.bias is not None:
        raise ValueError("This exercise assumes an unbiased projection.")
    dense = attn.o_proj(x)
    parts = [a @ b.T for a, b in zip(x.chunk(3, 1), w.chunk(3, 1))]
    combined = sum(parts)
    torch.testing.assert_close(combined, dense, atol=1e-5, rtol=1e-5)
    return {
        "layer": 0, "query_head": 0, "kv_head": 0, "query_position": len(k) - 1,
        "key_shape": list(k.shape), "value_shape": list(v.shape),
        "eager_output_first_4": reference[:4].tolist(),
        "dense_max_error_vs_eager": max_error(via_full, reference),
        "tile_checks": rows,
        "output_projection": {
            "scope": "CPU split and sum, three local tensors, no collective",
            "input_shape": list(x.shape), "partial_shape": list(parts[0].shape),
            "bytes_per_partial": parts[0].numel() * parts[0].element_size(),
            "first_partial_alone_error": max_error(parts[0], dense),
            "recombined_max_error": max_error(combined, dense),
        },
    }


def quantize(qkv, bits, group):
    """Symmetric per-group rounding in float32. No integer kernel or packing."""
    cap = 2 ** (bits - 1) - 1
    count, squared_error = 0, 0.0
    for weight, original in qkv:
        if original.shape[1] % group != 0:
            raise ValueError("Groups must divide each row.")
        groups = original.view(-1, group)
        step = groups.abs().amax(dim=1, keepdim=True) / cap
        safe = torch.where(step == 0, 1, step)
        rebuilt = ((groups / safe).round().clamp(-cap, cap) * safe).view_as(original)
        squared_error += float((rebuilt - original).square().sum())
        count += original.numel()
        weight.copy_(rebuilt)
    return {"bits": bits, "group": group, "rounded_weights": count,
            "weight_mse": squared_error / count, "scale_count": count // group}


def precision(model, tokenizer, ids):
    qkv = [(proj.weight, proj.weight.detach().clone()) for layer in model.model.layers
           for proj in (layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj)]

    def distribution():
        return model(input_ids=ids, use_cache=False).logits[0, -1].softmax(-1)

    base = distribution()
    reference_id = int(base.argmax())
    cases = []
    try:
        for bits, group in [(None, None), (8, 576), (4, 576), (4, 64)]:
            meta = quantize(qkv, bits, group) if bits else {"bits": None, "group": None}
            p = distribution() if bits else base
            best = int(p.argmax())
            cases.append(dict(meta, top_id=best, top_text=tokenizer.decode([best]),
                              top_probability=float(p[best]),
                              original_winner_probability=float(p[reference_id]),
                              total_variation=float((p - base).abs().sum() / 2)))
    finally:
        for weight, original in qkv:
            weight.copy_(original)
    torch.testing.assert_close(distribution(), base, atol=1e-6, rtol=1e-6)
    return {"scope": "Only QKV weights across all layers, float32 math, one next-token distribution",
            "restored_baseline_checked": True, "cases": cases}


def speculation(model, tokenizer, prompt):
    ids = tokenizer.apply_chat_template([{"role": "user", "content": prompt}],
        tokenize=True, add_generation_prompt=True, return_dict=False)

    def forward(prefix, draft):
        scores = model(input_ids=torch.tensor([prefix + draft]), use_cache=False).logits
        return scores[0, len(prefix) - 1:].argmax(-1).tolist()

    baseline = decode(ids, forward, tokenizer.eos_token_id, max_draft=0)
    spec = decode(ids, forward, tokenizer.eos_token_id, max_draft=4)
    if baseline["ids"] != spec["ids"]:
        raise RuntimeError("The two greedy runs emitted different tokens. Inspect numerical ties.")
    for step in spec["trace"]:
        for key in ("proposal", "committed", "target_greedy"):
            step[key + "_text"] = tokenizer.decode(step[key])
            step[key + "_tokens"] = [tokenizer.decode([t]) for t in step[key]]
    return {"prompt": prompt, "input_tokens": len(ids), "target_ids_equal": True,
            "answer": tokenizer.decode(spec["ids"]), "baseline": baseline, "speculative": spec}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase3", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    source = args.phase3 / "model"
    previous = json.loads((args.phase3 / "evidence/tokenization.json").read_text())
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True, trust_remote_code=False)
    ids = tokenizer.apply_chat_template(previous["messages"], tokenize=True,
            return_tensors="pt", add_generation_prompt=True, return_dict=False)
    if ids[0].tolist() != previous["chat_ids"] or ids.shape != (1, 38):
        raise ValueError("Use the saved Phase 3 hash-table chat with 38 positions.")
    model = AutoModelForCausalLM.from_pretrained(source, local_files_only=True,
        trust_remote_code=False, attn_implementation="eager", dtype=torch.float32).cpu().eval()
    summary = {
        "observed_at_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint_record": {k: previous[k] for k in ("model_id", "revision")},
        "device": str(next(model.parameters()).device), "dtype": str(model.dtype),
        "torch": str(torch.__version__), "transformers": transformers.__version__,
        "attention": attention(model, ids), "precision": precision(model, tokenizer, ids),
        "speculation_scope": "Full prefixes, greedy, up to 16 new tokens, draft length up to 4. No timing.",
        "greedy": [speculation(model, tokenizer, prompt) for prompt in (
            "Repeat exactly: The red fox jumps over the brown dog. The red fox jumps over the brown dog.",
            "Explain how a hash table handles collisions.",
        )],
        "exact_single_step": probability_check(),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print("Saved", args.out.name)
    print("Max error for tile 8:", summary["attention"]["tile_checks"][1]["max_error_vs_eager"])
    for row in summary["precision"]["cases"]:
        print("bits, group, top text, probability, total variation:", row["bits"], row["group"],
              repr(row["top_text"]), round(row["top_probability"], 6), round(row["total_variation"], 6))
    for row in summary["greedy"]:
        spec = row["speculative"]
        print("Baseline calls, speculative calls, accepted, proposed, matched output:",
              row["baseline"]["calls"], spec["calls"], spec["accepted"],
              spec["proposed"], row["target_ids_equal"])


if __name__ == "__main__":
    main()
