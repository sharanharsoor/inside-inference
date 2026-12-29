"""Learner-run inspection of temperature and sampling for one fixed next token."""

import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lab", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=20)
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()
    if args.draws < 1:
        parser.error("--draws must be positive")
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
    print("Loading the same CPU float32 model for one prompt forward...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        root / "model", local_files_only=True, trust_remote_code=False,
        dtype=torch.float32, attn_implementation="eager",
    ).to("cpu").eval()
    records = []
    with torch.inference_mode():
        output = model(input_ids=ids, use_cache=False)
        logits = output.logits[0, -1, :]
        greedy_id = int(logits.argmax().item())
        print("Greedy next token:", repr(tokenizer.decode([greedy_id])), "ID", greedy_id)
        print("Each draw is an alternative for the SAME first output token, not a continuation.")
        for temperature in (0.5, 1.0, 1.5):
            probabilities = (logits / temperature).softmax(dim=-1)
            values, indices = probabilities.topk(5)
            top = [
                {"id": int(index), "text": tokenizer.decode([int(index)]),
                 "probability": float(value)}
                for index, value in zip(indices, values)
            ]
            generator = torch.Generator(device="cpu").manual_seed(args.seed)
            sample_ids = torch.multinomial(
                probabilities, num_samples=args.draws, replacement=True, generator=generator
            ).tolist()
            counts = [
                {"id": token_id, "text": tokenizer.decode([token_id]), "count": count}
                for token_id, count in Counter(sample_ids).most_common()
            ]
            record = {
                "temperature": temperature,
                "greedy_id_after_scaling": int((logits / temperature).argmax().item()),
                "top_five_probabilities": top,
                "sampled_token_ids": sample_ids,
                "sampled_counts": counts,
            }
            records.append(record)
            print(f"\nTEMPERATURE {temperature}")
            print("Top five:", "; ".join(
                f'{item["text"]!r}: {item["probability"]:.4f}' for item in top
            ))
            print(f"{args.draws} independent draws:", "; ".join(
                f'{item["text"]!r}: {item["count"]}' for item in counts
            ))
    receipt = {
        "observed_at_utc": datetime.now(timezone.utc).isoformat(),
        "tokenizer_checkpoint_revision": previous["revision"],
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "device": "cpu",
        "dtype": "torch.float32",
        "forward_calls": 1,
        "input_tokens": int(ids.shape[1]),
        "seed_reset_per_temperature": args.seed,
        "independent_draws_per_temperature": args.draws,
        "additional_top_k_or_top_p_filter": False,
        "greedy_token": {"id": greedy_id, "text": tokenizer.decode([greedy_id])},
        "temperature_results": records,
    }
    destination = root / "evidence" / "sampling-inspection.json"
    destination.write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n")
    print("\nSaved:", destination)
    print("Temperature rescales the same final logits; no additional model forwards were run.")


if __name__ == "__main__":
    main()
