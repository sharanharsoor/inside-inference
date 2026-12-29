"""Learner-run inspection of one layer's Q/K/V projections and KV reuse."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lab", type=Path, required=True)
    args = parser.parse_args()
    root = args.lab.expanduser().resolve()
    previous = json.loads((root / "evidence" / "tokenization.json").read_text())
    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(
        root / "model", local_files_only=True, trust_remote_code=False
    )
    ids = tokenizer.apply_chat_template(
        previous["messages"], tokenize=True, add_generation_prompt=True,
        return_tensors="pt", return_dict=False,
    )
    if ids[0].tolist() != previous["chat_ids"]:
        raise RuntimeError("The input differs from the saved tokenizer checkpoint.")
    print("Loading the same CPU float32 model to inspect the first attention layer...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        root / "model", local_files_only=True, trust_remote_code=False,
        dtype=torch.float32, attn_implementation="eager",
    ).to("cpu").eval()
    attention = model.model.layers[0].self_attn
    projections = {}

    def capture(name):
        def hook(module, inputs, output):
            projections[name] = {
                "input_shape": list(inputs[0].shape),
                "output_shape": list(output.shape),
            }
        return hook

    def snapshot(output, input_length):
        layer = output.past_key_values.layers[0]
        return {
            "fresh_input_tokens": input_length,
            "projections_before_head_reshape_and_RoPE": dict(projections),
            "first_layer_attention_weights_shape": list(output.attentions[0].shape),
            "first_layer_cached_K_shape": list(layer.keys.shape),
            "first_layer_cached_V_shape": list(layer.values.shape),
            "cached_token_positions": int(output.past_key_values.get_seq_length()),
        }

    handles = [
        getattr(attention, name).register_forward_hook(capture(name))
        for name in ("q_proj", "k_proj", "v_proj")
    ]
    try:
        with torch.inference_mode():
            prefill = model(input_ids=ids, use_cache=True, output_attentions=True)
            # Copy lengths/shapes before decoding mutates the cache in place.
            prefill_record = snapshot(prefill, int(ids.shape[1]))
            next_id = prefill.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            projections.clear()
            decode = model(
                input_ids=next_id, past_key_values=prefill.past_key_values,
                attention_mask=torch.ones(
                    (ids.shape[0], ids.shape[1] + 1), dtype=torch.long
                ),
                use_cache=True, output_attentions=True,
            )
            decode_record = snapshot(decode, int(next_id.shape[1]))
    finally:
        for handle in handles:
            handle.remove()
    summary = {
        "observed_at_utc": datetime.now(timezone.utc).isoformat(),
        "tokenizer_checkpoint_revision": previous["revision"],
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "device": str(next(model.parameters()).device),
        "dtype": str(next(model.parameters()).dtype),
        "inspected_layer_index": 0,
        "hidden_size": model.config.hidden_size,
        "query_heads": model.config.num_attention_heads,
        "kv_heads": model.config.num_key_value_heads,
        "head_dimension": attention.head_dim,
        "query_heads_per_kv_head": attention.num_key_value_groups,
        "prompt_selected_token": tokenizer.decode(next_id[0]),
        "prefill": prefill_record,
        "cached_decode": decode_record,
        "forward_calls": 2,
    }
    destination = root / "evidence" / "qkv-inspection.json"
    destination.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print("Saved:", destination)
    print("Projection hooks record shapes before head reshaping and positional rotation.")
    print("Cached K has positional rotation applied; raw projected K is an earlier stage.")


if __name__ == "__main__":
    main()
