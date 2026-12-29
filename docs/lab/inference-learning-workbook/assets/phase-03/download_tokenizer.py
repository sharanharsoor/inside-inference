"""Learner-run download of pinned tokenizer assets, without model weights."""

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from huggingface_hub import snapshot_download

MODEL_ID = "HuggingFaceTB/SmolLM2-135M-Instruct"
REVISION = "12fd25f77366fa6b3b4b768ec3050bf629380bac"
TOKENIZER_FILES = [
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.json",
    "merges.txt",
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lab", type=Path, required=True)
    args = parser.parse_args()
    root = args.lab.expanduser().resolve()
    model_dir = root / "model"
    evidence = root / "evidence"
    evidence.mkdir(parents=True, exist_ok=True)
    for name in ("chat_template.jinja", "chat_templates"):
        if (model_dir / name).exists():
            raise RuntimeError(f"Unexpected template override: {model_dir / name}")
    print(f"Downloading tokenizer assets from {MODEL_ID}@{REVISION}")
    print("No model weights or custom Python files are requested.")
    snapshot_download(
        repo_id=MODEL_ID,
        revision=REVISION,
        local_dir=model_dir,
        allow_patterns=TOKENIZER_FILES,
    )
    for name in TOKENIZER_FILES:
        if not (model_dir / name).is_file():
            raise FileNotFoundError(f"Required tokenizer asset missing: {name}")
    files = []
    for name in TOKENIZER_FILES:
        path = model_dir / name
        if path.is_file():
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            files.append({"file": name, "bytes": path.stat().st_size, "sha256": digest})
    record = {
        "observed_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_id": MODEL_ID,
        "revision": REVISION,
        "stage": "tokenizer_assets_only",
        "files": files,
    }
    destination = evidence / "tokenizer-identity.json"
    destination.write_text(json.dumps(record, indent=2) + "\n")
    print("Saved tokenizer identity:", destination)
    print("Download complete. Tokenization and model inference have not been tested.")


if __name__ == "__main__":
    main()
