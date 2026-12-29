"""Learner-run one-question D3 inference on CPU, using an already downloaded package."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time


MODEL_ID = "vllm-sr/d3.1-nano"
REVISION = "2235850e24a41221d669e87578e87f845dd3388b"
STATE = "Explain how a hash table handles collisions and why lookup is often O(1)."
QUESTIONS = {
    "subject": {
        "type": "choice",
        "instructions": "Choose the primary subject needed to fulfill this request.",
        "criteria": {
            "computer science": "Programming, algorithms, data structures, or debugging software.",
            "math": "Mathematical calculations, algebra, calculus, or proofs.",
            "other": "A primary subject outside computer science and mathematics.",
        },
    }
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lab", type=Path, required=True)
    args = parser.parse_args()
    lab = args.lab.expanduser().resolve()
    model_dir = lab / "model"
    evidence = lab / "evidence"
    identity = json.loads((evidence / "model-identity.json").read_text())
    if identity.get("repo_id") != MODEL_ID or identity.get("revision") != REVISION:
        raise SystemExit("Model identity does not match this prepared experiment.")
    for name in ("decision_config.json", "MODEL_MANIFEST.json", "modeling_d3.py",
                 "model.safetensors", "readout.safetensors"):
        path = model_dir / name
        if not path.is_file() or path.stat().st_size == 0:
            raise SystemExit(f"Missing required local package file: {name}")

    # Set before importing Transformers so inner loaders also remain offline.
    os.environ["HF_HUB_OFFLINE"] = "1"
    from transformers import AutoModel

    print(f"Loading pinned {MODEL_ID} from {model_dir} on CPU...", flush=True)
    load_start = time.perf_counter()
    model = AutoModel.from_pretrained(str(model_dir), trust_remote_code=True,
                                     local_files_only=True, device="cpu", batch_size=1,
                                     verify="full")
    load_seconds = time.perf_counter() - load_start
    if not callable(getattr(model, "system_one", None)):
        raise SystemExit("Loaded object does not expose the Decision-model API.")
    print(f"Model initialization, including full package verification: {load_seconds:.3f}s", flush=True)
    print("Input:", STATE, flush=True)
    print("Question:", QUESTIONS["subject"]["instructions"], flush=True)
    decision_start = time.perf_counter()
    result = model.system_one(state=STATE, questions=QUESTIONS)
    decision_seconds = time.perf_counter() - decision_start
    if not isinstance(result, dict) or "answers" not in result:
        raise SystemExit("Unexpected Decision-model response; inspect the installed package API.")
    print("Answers:", flush=True)
    print(json.dumps(result["answers"], indent=2))
    print(f"First system_one call: {decision_seconds:.3f}s (not a benchmark)")
    evidence.mkdir(parents=True, exist_ok=True)
    observed = datetime.now(timezone.utc)
    path = evidence / f"first-decision-{observed.strftime('%Y%m%dT%H%M%S%fZ')}.json"
    payload = {"observed_at_utc": observed.isoformat(), "repo_id": MODEL_ID,
               "revision": REVISION, "device": "cpu", "batch_size": 1,
               "state": STATE, "questions": QUESTIONS, "answers": result["answers"],
               "initialization_seconds_including_verification": load_seconds,
               "first_system_one_call_seconds": decision_seconds,
               "measurement_scope": "one reference-runtime call, not pure forward latency"}
    path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Saved result: {path}")


if __name__ == "__main__":
    main()
