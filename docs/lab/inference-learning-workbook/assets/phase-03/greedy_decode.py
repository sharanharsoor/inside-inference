"""Learner-run greedy decoding with full-prefix recomputation and no KV reuse."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import torch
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
    ids = tokenizer.apply_chat_template(
        previous["messages"], tokenize=True, add_generation_prompt=True,
        return_tensors="pt", return_dict=False,
    )
    if ids[0].tolist() != previous["chat_ids"]:
        raise RuntimeError("The input IDs differ from the saved tokenizer checkpoint.")
    print("Loading SmolLM2 for full-prefix greedy decoding on CPU...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        root / "model", local_files_only=True, trust_remote_code=False,
        dtype=torch.float32, attn_implementation="eager",
    ).to("cpu").eval()
    generated_ids = []
    rows = []
    stop_reason = "max_new_tokens"
    with torch.inference_mode():
        for step in range(args.max_new_tokens):
            result = model(input_ids=ids, use_cache=False)
            next_id = result.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            token_id = int(next_id.item())
            row = {
                "step": step + 1,
                "input_tokens": int(ids.shape[1]),
                "selected_token_id": token_id,
                "selected_token_text": tokenizer.decode([token_id]),
            }
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)
            generated_ids.append(token_id)
            ids = torch.cat([ids, next_id], dim=-1)
            if token_id == tokenizer.eos_token_id:
                stop_reason = "eos_token"
                break
    summary = {
        "observed_at_utc": datetime.now(timezone.utc).isoformat(),
        "tokenizer_checkpoint_revision": previous["revision"],
        "decoding": "greedy_argmax",
        "use_cache": False,
        "max_new_tokens": args.max_new_tokens,
        "generated_token_ids": generated_ids,
        "generated_text": tokenizer.decode(generated_ids, skip_special_tokens=True),
        "stop_reason": stop_reason,
        "steps": rows,
    }
    destination = root / "evidence" / "greedy-decode.json"
    destination.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print("\nGENERATED TEXT:", summary["generated_text"])
    print("STOP REASON:", stop_reason)
    print("Saved:", destination)


if __name__ == "__main__":
    main()
