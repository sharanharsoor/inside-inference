"""Learner-run comparison of full-prefix and KV-cached greedy decoding."""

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
    parser.add_argument("--max-new-tokens", type=int, default=12)
    args = parser.parse_args()
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")
    root = args.lab.expanduser().resolve()
    previous = json.loads((root / "evidence" / "tokenization.json").read_text())
    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(
        root / "model", local_files_only=True, trust_remote_code=False
    )
    prefix = tokenizer.apply_chat_template(
        previous["messages"], tokenize=True, add_generation_prompt=True,
        return_tensors="pt", return_dict=False,
    )
    if prefix[0].tolist() != previous["chat_ids"]:
        raise RuntimeError("The input differs from the saved tokenizer checkpoint.")
    print("Loading one CPU float32 model for both decoding paths...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        root / "model", local_files_only=True, trust_remote_code=False,
        dtype=torch.float32, attn_implementation="eager",
    ).to("cpu").eval()
    print("Both paths run for validation. Their input totals are counted separately.")
    cache = None
    pending_token = None
    rows = []
    generated = []
    stop_reason = "max_new_tokens"
    with torch.inference_mode():
        for step in range(args.max_new_tokens):
            # Do not pass a cache to this independent full-prefix reference.
            reference = model(input_ids=prefix, use_cache=False)
            fresh_input = prefix if cache is None else pending_token
            cached = model(
                input_ids=fresh_input, past_key_values=cache,
                attention_mask=torch.ones_like(prefix), use_cache=True,
            )
            cache = cached.past_key_values
            reference_logits = reference.logits[:, -1, :]
            cached_logits = cached.logits[:, -1, :]
            try:
                torch.testing.assert_close(
                    cached_logits, reference_logits, atol=1e-4, rtol=1e-4
                )
            except AssertionError as error:
                raise RuntimeError(f"Logits comparison failed at step {step + 1}") from error
            reference_id = reference_logits.argmax(dim=-1, keepdim=True)
            cached_id = cached_logits.argmax(dim=-1, keepdim=True)
            if not torch.equal(reference_id, cached_id):
                raise RuntimeError(f"Greedy token IDs differ at step {step + 1}")
            token_id = int(cached_id.item())
            row = {
                "step": step + 1,
                "uncached_input_tokens": int(prefix.shape[1]),
                "cached_fresh_input_tokens": int(fresh_input.shape[1]),
                "kv_tokens_after_forward": int(cache.get_seq_length()),
                "selected_token_id": token_id,
                "selected_token_text": tokenizer.decode([token_id]),
                "max_abs_logit_difference": float((cached_logits - reference_logits).abs().max()),
                "first_layer_K_shape": list(cache.layers[0].keys.shape),
                "first_layer_V_shape": list(cache.layers[0].values.shape),
            }
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)
            generated.append(token_id)
            prefix = torch.cat([prefix, cached_id], dim=-1)
            pending_token = cached_id
            if token_id == tokenizer.eos_token_id:
                stop_reason = "eos_token"
                break
    summary = {
        "observed_at_utc": datetime.now(timezone.utc).isoformat(),
        "tokenizer_checkpoint_revision": previous["revision"],
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "device": "cpu",
        "dtype": "torch.float32",
        "uncached_input_positions_total": sum(row["uncached_input_tokens"] for row in rows),
        "cached_fresh_input_positions_total": sum(row["cached_fresh_input_tokens"] for row in rows),
        "forward_calls_per_path": len(rows),
        "all_step_logits_close": True,
        "all_step_greedy_tokens_match": True,
        "final_cache_tokens": int(cache.get_seq_length()),
        "final_prompt_plus_output_tokens": int(prefix.shape[1]),
        "generated_token_ids": generated,
        "generated_text": tokenizer.decode(generated, skip_special_tokens=True),
        "stop_reason": stop_reason,
        "steps": rows,
    }
    destination = root / "evidence" / "kv-decode-comparison.json"
    destination.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print("\nRESULT:", json.dumps({key: value for key, value in summary.items() if key != "steps"}, indent=2))
    print("Saved:", destination)
    print("Input-position counts are not FLOP counts or a speed benchmark.")


if __name__ == "__main__":
    main()
