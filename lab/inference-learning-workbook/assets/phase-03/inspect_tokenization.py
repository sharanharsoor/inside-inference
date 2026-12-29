"""Learner-run, local-only inspection of text and chat tokenization."""

import argparse
import hashlib
import importlib.metadata
import json
from datetime import datetime, timezone
from pathlib import Path

from transformers import AutoTokenizer

from download_tokenizer import MODEL_ID, REVISION, TOKENIZER_FILES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lab", type=Path, required=True)
    args = parser.parse_args()
    root = args.lab.expanduser().resolve()
    identity = json.loads((root / "evidence" / "tokenizer-identity.json").read_text())
    if identity["model_id"] != MODEL_ID or identity["revision"] != REVISION:
        raise RuntimeError("Tokenizer identity differs from this checkpoint's pin.")
    model_dir = root / "model"
    for name in ("chat_template.jinja", "chat_templates"):
        if (model_dir / name).exists():
            raise RuntimeError(f"Unexpected template override: {model_dir / name}")
    if {row["file"] for row in identity["files"]} != set(TOKENIZER_FILES):
        raise RuntimeError("Tokenizer manifest does not contain the expected file set.")
    for row in identity["files"]:
        path = model_dir / row["file"]
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if path.stat().st_size != row["bytes"] or digest != row["sha256"]:
            raise RuntimeError(f"Tokenizer asset changed since download: {path.name}")
    tokenizer = AutoTokenizer.from_pretrained(
        model_dir, local_files_only=True, trust_remote_code=False
    )
    examples = []
    for text in ["hello world", "Hello world", "hello  world", "invoice 12345", "发票 12345"]:
        ids = tokenizer.encode(text, add_special_tokens=False)
        row = {
            "text": text,
            "characters": len(text),
            "token_count": len(ids),
            "ids": ids,
            "pieces": tokenizer.convert_ids_to_tokens(ids),
        }
        examples.append(row)
        print(json.dumps(row, ensure_ascii=False))

    prompt = "Explain how a hash table handles collisions."
    messages = [{"role": "user", "content": prompt}]
    rendered = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    chat_ids = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_dict=False
    )
    if tokenizer.encode(rendered, add_special_tokens=False) != chat_ids:
        raise RuntimeError("Direct chat tokenization differs from the rendered-text path.")

    record = {
        "observed_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_id": identity["model_id"],
        "revision": identity["revision"],
        "transformers": importlib.metadata.version("transformers"),
        "tokenizer_class": type(tokenizer).__name__,
        "examples": examples,
        "messages": messages,
        "rendered_chat": rendered,
        "chat_ids": chat_ids,
        "raw_question_token_count": len(tokenizer.encode(prompt, add_special_tokens=False)),
        "chat_token_count": len(chat_ids),
        "eos_token_id": tokenizer.eos_token_id,
        "pad_token_id": tokenizer.pad_token_id,
        "chat_template": tokenizer.chat_template,
    }
    print("\nRENDERED CHAT:\n" + rendered)
    print("RAW QUESTION TOKEN COUNT:", record["raw_question_token_count"])
    print("FORMATTED CHAT TOKEN COUNT:", record["chat_token_count"])
    print("CHAT TOKEN IDS:", chat_ids)
    print("Rendered-text and direct-chat token IDs match.")
    destination = root / "evidence" / "tokenization.json"
    destination.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n")
    print("Saved:", destination)
    print("Tokenizer checkpoint complete. No model forward pass or generation was run.")


if __name__ == "__main__":
    main()
