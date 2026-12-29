"""Resolve a public model revision, inspect total size, then download that SHA.

Requires huggingface_hub in the learner's selected engine environment.
This helper performs no action when imported. It does not use an HF token.
"""
import argparse
import json
from pathlib import Path


def main():
    from huggingface_hub import HfApi, snapshot_download
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--revision", default="main")
    p.add_argument("--max-bytes", type=int, default=2 * 1024**3)
    args = p.parse_args()
    info = HfApi(token=False).model_info(args.repo, revision=args.revision, files_metadata=True)
    sizes = [file.size for file in info.siblings]
    if any(size is None for size in sizes):
        raise SystemExit("STOP: repository sizes are incomplete; inspect the model file list before downloading.")
    total = sum(sizes)
    manifest = {"repo_id": args.repo, "revision": info.sha, "repository_bytes": total,
                "repository_GiB": total / 1024**3, "state": "metadata_checked"}
    print(json.dumps(manifest, indent=2))
    if total > args.max_bytes:
        raise SystemExit("STOP: model repository exceeds the selected lab download budget.")
    destination = Path(args.output).expanduser().resolve()
    receipt = Path(args.manifest).expanduser().resolve()
    if receipt.exists():
        previous = json.loads(receipt.read_text())
        if (previous.get("repo_id"), previous.get("revision")) != (args.repo, info.sha):
            raise SystemExit("STOP: destination receipt names a different model revision; use a new output directory.")
    destination.mkdir(parents=True, exist_ok=True)
    receipt.parent.mkdir(parents=True, exist_ok=True)
    receipt.write_text(json.dumps(manifest, indent=2) + "\n")
    snapshot_download(repo_id=args.repo, revision=info.sha, local_dir=str(destination), token=False)
    manifest.update(state="download_returned", path=str(destination))
    receipt.write_text(json.dumps(manifest, indent=2) + "\n")
    print("Download returned. This is not proof the engine can load or serve the model.")


if __name__ == "__main__":
    main()
