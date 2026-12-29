"""Phase 4.5. Ask the local Qwen model the same question without HTTP."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lab", type=Path, required=True)
    lab = parser.parse_args().lab.expanduser().resolve()
    model = lab / "models" / "qwen05-mlx"
    for name in ("config.json", "tokenizer.json", "model.safetensors"):
        if not (model / name).is_file():
            raise SystemExit(f"Missing local model file: {model / name}")

    from vllm import LLM, SamplingParams

    # Match the local server's model and memory settings.
    print("Initializing vLLM from the local Qwen snapshot...", flush=True)
    start = perf_counter()
    llm = LLM(
        model=str(model),
        max_model_len=2048,
        max_num_seqs=4,
        max_num_batched_tokens=512,
        kv_cache_memory_bytes=268435456,
        enable_prefix_caching=True,
    )
    init_seconds = perf_counter() - start

    # This inspection is specific to the installed vLLM 0.35.0 layout.
    core = getattr(getattr(llm, "llm_engine", None), "engine_core", None)
    client = type(core).__name__ if core is not None else "unavailable"
    print(f"Engine client: {client}", flush=True)

    question = "Explain a queue in two sentences."
    messages = [{"role": "user", "content": question}]
    params = SamplingParams(temperature=0, max_tokens=96)
    start = perf_counter()
    request = llm.chat(messages, sampling_params=params, use_tqdm=False)[0]
    chat_seconds = perf_counter() - start
    answer = request.outputs[0]
    if not answer.text.strip() or not answer.token_ids:
        raise RuntimeError(f"Empty completion. Finish reason: {answer.finish_reason}")

    now = datetime.now(timezone.utc)
    report = {
        "observed_at_utc": now.isoformat(),
        "model_directory": model.name,
        "interface": "LLM.chat",
        "engine_client": client,
        "question": question,
        "answer": answer.text,
        "prompt_tokens": len(request.prompt_token_ids),
        "completion_tokens": len(answer.token_ids),
        "finish_reason": answer.finish_reason,
        "engine_init_seconds": round(init_seconds, 4),
        "chat_call_seconds": round(chat_seconds, 4),
    }
    output = lab / "evidence" / f"offline-chat-{now:%Y%m%dT%H%M%S%fZ}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    result = json.dumps(report, ensure_ascii=False, indent=2)
    print(result)
    with output.open("x", encoding="utf-8") as stream:
        stream.write(result + "\n")
    print(f"Saved: {output}")


# A spawned macOS worker imports this file. Only the parent launches the lab.
if __name__ == "__main__":
    main()
