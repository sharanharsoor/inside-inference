"""Learner-run: one CPU forward pass over the previously inspected chat."""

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
    input_ids = tokenizer.apply_chat_template(
        previous["messages"], tokenize=True, add_generation_prompt=True,
        return_tensors="pt", return_dict=False,
    )
    if input_ids[0].tolist() != previous["chat_ids"]:
        raise RuntimeError("The input IDs differ from the saved tokenizer checkpoint.")
    print("Loading SmolLM2 weights on CPU as float32...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        root / "model", local_files_only=True, trust_remote_code=False,
        dtype=torch.float32, attn_implementation="eager",
    ).to("cpu").eval()
    with torch.inference_mode():
        result = model(input_ids=input_ids, use_cache=False)
    last_logits = result.logits[0, -1, :]
    probabilities = last_logits.softmax(dim=-1)
    greedy_id = int(last_logits.argmax().item())
    values, indices = probabilities.topk(5)
    candidates = [
        {"id": int(index), "text": tokenizer.decode([int(index)]),
         "probability": float(value)}
        for index, value in zip(indices, values)
    ]
    summary = {
        "observed_at_utc": datetime.now(timezone.utc).isoformat(),
        "tokenizer_checkpoint_revision": previous["revision"],
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "device": str(next(model.parameters()).device),
        "dtype": str(next(model.parameters()).dtype),
        "input_ids_shape": list(input_ids.shape),
        "logits_shape": list(result.logits.shape),
        "last_position_logits_shape": list(last_logits.shape),
        "vocabulary_size": int(result.logits.shape[-1]),
        "top_next_tokens": candidates,
        "greedy_next_token": {
            "id": greedy_id,
            "text": tokenizer.decode([greedy_id]),
            "probability": float(probabilities[greedy_id]),
        },
        "forward_calls": 1,
        "use_cache": False,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    destination = root / "evidence" / "first-forward.json"
    destination.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print("Saved:", destination)
    print("One prompt forward pass completed. No repeated generation was run.")


if __name__ == "__main__":
    main()
