"""Learner-run CPU timing of prompt prefill and cached decode workloads."""

import argparse
import json
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

CASES = ((64, 8), (256, 8), (64, 32), (256, 32))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lab", type=Path, required=True)
    parser.add_argument("--repetitions", type=int, default=3)
    args = parser.parse_args()
    if args.repetitions < 1:
        parser.error("--repetitions must be positive")
    root = args.lab.expanduser().resolve()
    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(
        root / "model", local_files_only=True, trust_remote_code=False
    )
    print("Loading the same model on CPU in float32; loading is outside trial timers.", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        root / "model", local_files_only=True, trust_remote_code=False,
        dtype=torch.float32, attn_implementation="eager",
    ).to("cpu").eval()
    seed = tokenizer.encode(
        "Explain how a hash table handles collisions. ", add_special_tokens=False
    )
    prompts = {
        length: torch.tensor(
            [(seed * (length // len(seed) + 1))[:length]], dtype=torch.long
        )
        for length, _ in CASES
    }

    def trial(prompt_tokens, output_tokens, repetition):
        ids = prompts[prompt_tokens]
        if prompt_tokens + output_tokens - 1 > model.config.max_position_embeddings:
            raise ValueError("The workload exceeds this model's position limit.")
        decode_forward_ms = []
        with torch.inference_mode():
            start = time.perf_counter()
            result = model(input_ids=ids, use_cache=True)
            prefill_end = time.perf_counter()
            next_id = result.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            ready_times_ms = [(time.perf_counter() - start) * 1000]
            cache = result.past_key_values
            del result
            for step in range(1, output_tokens):
                mask = torch.ones((1, prompt_tokens + step), dtype=torch.long)
                decode_start = time.perf_counter()
                result = model(
                    input_ids=next_id, past_key_values=cache,
                    attention_mask=mask, use_cache=True,
                )
                decode_end = time.perf_counter()
                next_id = result.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                ready_times_ms.append((time.perf_counter() - start) * 1000)
                cache = result.past_key_values
                del result
                decode_forward_ms.append((decode_end - decode_start) * 1000)
            total_local_ms = (time.perf_counter() - start) * 1000
        cache_tokens = int(cache.get_seq_length())
        if cache_tokens != prompt_tokens + output_tokens - 1:
            raise RuntimeError("The observed cache length differs from the workload.")
        kv_bytes = sum(
            layer.keys.numel() * layer.keys.element_size()
            + layer.values.numel() * layer.values.element_size()
            for layer in cache.layers
        )
        return {
            "prompt_tokens": prompt_tokens,
            "output_tokens": output_tokens,
            "repetition": repetition,
            "prefill_forward_ms": (prefill_end - start) * 1000,
            "first_token_ready_ms": ready_times_ms[0],
            "mean_decode_forward_ms": statistics.mean(decode_forward_ms),
            "total_local_ms": total_local_ms,
            "logical_kv_bytes": kv_bytes,
            "logical_kv_MiB": kv_bytes / (1024 ** 2),
            "final_cache_tokens": cache_tokens,
            "ready_times_ms": ready_times_ms,
            "decode_forward_ms": decode_forward_ms,
        }

    print("Real model computation with repeated-text token inputs; EOS stopping is disabled.")
    for prompt_tokens, output_tokens in CASES:
        print(f"Unmeasured warm-up: prompt={prompt_tokens}, output={output_tokens}", flush=True)
        trial(prompt_tokens, output_tokens, -1)
    rows = []
    for repetition in range(args.repetitions):
        for prompt_tokens, output_tokens in CASES:
            row = trial(prompt_tokens, output_tokens, repetition)
            rows.append(row)
            print(json.dumps({
                key: value for key, value in row.items()
                if key not in ("ready_times_ms", "decode_forward_ms")
            }), flush=True)
    summaries = []
    for prompt_tokens, output_tokens in CASES:
        group = [row for row in rows if (
            row["prompt_tokens"], row["output_tokens"]
        ) == (prompt_tokens, output_tokens)]
        summary = {"prompt_tokens": prompt_tokens, "output_tokens": output_tokens}
        for metric in ("prefill_forward_ms", "first_token_ready_ms", "mean_decode_forward_ms", "total_local_ms"):
            values = [row[metric] for row in group]
            summary[metric] = {
                "median": statistics.median(values),
                "min": min(values),
                "max": max(values),
            }
        summary["logical_kv_MiB"] = group[0]["logical_kv_MiB"]
        summary["final_cache_tokens"] = group[0]["final_cache_tokens"]
        summaries.append(summary)
    receipt = {
        "observed_at_utc": datetime.now(timezone.utc).isoformat(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "device": "cpu",
        "dtype": "torch.float32",
        "threads": torch.get_num_threads(),
        "warmup_trials": len(CASES),
        "repetitions": args.repetitions,
        "eos_stopping": False,
        "prompt_construction": "Repeated fixed text token IDs, truncated to exact lengths; no chat template",
        "trials": rows,
        "summaries": summaries,
    }
    destination = root / "evidence" / "prefill-decode-timing.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(receipt, indent=2) + "\n")
    print("\nSUMMARY: milliseconds, median/min/max over measured trials")
    for summary in summaries:
        print(json.dumps(summary), flush=True)
    print("Saved all raw trials and summaries:", destination)
    print("Logical KV tensor size is separate from process memory. These are local CPU timings.")


if __name__ == "__main__":
    main()
