"""Learner-run short cached generations with greedy and sampled selection."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

CASES = (
    ("greedy", None, None),
    ("sampling", 1.0, 123),
    ("sampling", 1.0, 456),
    ("sampling", 0.5, 123),
    ("sampling", 1.5, 123),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lab", type=Path, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=24)
    args = parser.parse_args()
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")
    root = args.lab.expanduser().resolve()
    previous = json.loads((root / "evidence" / "tokenization.json").read_text())
    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(
        root / "model", local_files_only=True, trust_remote_code=False
    )
    prompt = tokenizer.apply_chat_template(
        previous["messages"], tokenize=True, add_generation_prompt=True,
        return_tensors="pt", return_dict=False,
    )
    if prompt[0].tolist() != previous["chat_ids"]:
        raise RuntimeError("The input differs from the saved tokenizer checkpoint.")
    print("Loading one CPU float32 model; each generation starts with fresh KV...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        root / "model", local_files_only=True, trust_remote_code=False,
        dtype=torch.float32, attn_implementation="eager",
    ).to("cpu").eval()
    if prompt.shape[1] + args.max_new_tokens - 1 > model.config.max_position_embeddings:
        raise ValueError("The requested output exceeds the model's position limit.")

    def generate(mode, temperature, seed):
        cache = None
        fresh_input = prompt
        generated = []
        steps = []
        stop_reason = "max_new_tokens"
        generator = None if seed is None else torch.Generator(device="cpu").manual_seed(seed)
        with torch.inference_mode():
            for step in range(args.max_new_tokens):
                output = model(
                    input_ids=fresh_input, past_key_values=cache,
                    attention_mask=torch.ones((1, prompt.shape[1] + step), dtype=torch.long),
                    use_cache=True,
                )
                logits = output.logits[:, -1, :]
                if mode == "greedy":
                    probabilities = logits.softmax(dim=-1)
                    selected = logits.argmax(dim=-1, keepdim=True)
                else:
                    probabilities = (logits / temperature).softmax(dim=-1)
                    selected = torch.multinomial(probabilities, num_samples=1, generator=generator)
                cache = output.past_key_values
                token_id = int(selected.item())
                steps.append({
                    "output_position": step + 1,
                    "fresh_input_tokens": int(fresh_input.shape[1]),
                    "cache_tokens_after_forward": int(cache.get_seq_length()),
                    "selected_token_id": token_id,
                    "selected_token_text": tokenizer.decode([token_id]),
                    "selected_token_probability": float(probabilities[0, token_id]),
                })
                generated.append(token_id)
                fresh_input = selected
                if token_id == tokenizer.eos_token_id:
                    stop_reason = "eos_token"
                    break
        return {
            "mode": mode,
            "temperature": temperature,
            "seed": seed,
            "generated_token_ids": generated,
            "generated_text": tokenizer.decode(generated, skip_special_tokens=True),
            "selected_output_tokens": len(generated),
            "stop_reason": stop_reason,
            "steps": steps,
        }

    results = []
    for mode, temperature, seed in CASES:
        print(f"\nMODE={mode} TEMPERATURE={temperature} SEED={seed}", flush=True)
        result = generate(mode, temperature, seed)
        results.append(result)
        print("FIRST SIX TOKEN PIECES:", repr([
            step["selected_token_text"] for step in result["steps"][:6]
        ]))
        print("GENERATED TEXT:", result["generated_text"])
        print("SELECTED TOKENS:", result["selected_output_tokens"], "STOP:", result["stop_reason"], flush=True)
    receipt = {
        "observed_at_utc": datetime.now(timezone.utc).isoformat(),
        "tokenizer_checkpoint_revision": previous["revision"],
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "device": "cpu",
        "dtype": "torch.float32",
        "prompt_token_ids": prompt[0].tolist(),
        "max_new_tokens": args.max_new_tokens,
        "use_cache": True,
        "fresh_cache_per_generation": True,
        "additional_top_k_or_top_p_filter": False,
        "results": results,
    }
    destination = root / "evidence" / "sampled-generations.json"
    destination.write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n")
    print("\nSaved:", destination)
    print("Selected tokens become inputs to subsequent passes until stopping.")
    print("The final selected token is not processed again after the loop stops.")


if __name__ == "__main__":
    main()
