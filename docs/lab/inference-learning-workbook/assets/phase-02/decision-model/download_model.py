"""Learner-run pinned D3 download. Does not import or execute model code."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path


MODEL_ID = "vllm-sr/d3.1-nano"
REVISION = "2235850e24a41221d669e87578e87f845dd3388b"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lab", type=Path, required=True)
    args = parser.parse_args()
    lab = args.lab.expanduser().resolve()
    model_dir = lab / "model"
    evidence = lab / "evidence"
    identity_path = evidence / "model-identity.json"
    if identity_path.exists():
        previous = json.loads(identity_path.read_text())
        if previous.get("repo_id") != MODEL_ID or previous.get("revision") != REVISION:
            raise SystemExit("This lab records a different model identity. Inspect it before reuse.")

    from huggingface_hub import snapshot_download

    print(f"Repository: {MODEL_ID}", flush=True)
    print(f"Pinned revision: {REVISION}", flush=True)
    print(f"Downloading the complete package to: {model_dir}", flush=True)
    snapshot_download(repo_id=MODEL_ID, revision=REVISION, local_dir=str(model_dir),
                      token=False, max_workers=4)
    for name in ("config.json", "decision_config.json", "MODEL_MANIFEST.json",
                 "modeling_d3.py", "d3_runtime.py", "model.safetensors", "readout.safetensors"):
        path = model_dir / name
        if not path.is_file() or path.stat().st_size == 0:
            raise SystemExit(f"Download is missing a required package file: {name}")
    evidence.mkdir(parents=True, exist_ok=True)
    identity = {"repo_id": MODEL_ID, "revision": REVISION, "model_dir": str(model_dir),
                "download_completed_at_utc": datetime.now(timezone.utc).isoformat(),
                "stage": "package_downloaded_not_model_tested"}
    identity_path.write_text(json.dumps(identity, indent=2) + "\n")
    print(f"Saved model identity: {identity_path}")
    print("Download completed; model initialization and prediction have not been tested.")


if __name__ == "__main__":
    main()
