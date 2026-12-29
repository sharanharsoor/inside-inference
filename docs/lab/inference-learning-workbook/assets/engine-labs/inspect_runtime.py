"""Record installed engine metadata without importing a model or executing inference."""

import argparse
import importlib.metadata as metadata
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    packages = {}
    for name in ("vllm", "vllm-metal", "mlx", "mlx-lm", "torch", "transformers"):
        try:
            dist = metadata.distribution(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
            continue
        origin = dist.read_text("direct_url.json")
        packages[name] = {
            "version": dist.version,
            "direct_url": json.loads(origin) if origin else None,
        }
    report = {
        "observed_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "machine": platform.machine(),
        "platform": platform.platform(),
        "executable": sys.executable,
        "packages": packages,
        "scope": "Installed distribution metadata; no model import, load or inference",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    print("Saved:", args.output)
    missing = [name for name in ("vllm", "vllm-metal", "mlx", "mlx-lm") if packages[name] is None]
    if missing:
        raise SystemExit("Missing required distributions: " + ", ".join(missing))
    if platform.machine() != "arm64" or sys.version_info[:2] != (3, 13):
        raise SystemExit("This lab expects native arm64 Python 3.13.")
    if sys.version_info[:3] < (3, 13, 13):
        raise SystemExit("Use Python 3.13.13 or newer within the 3.13 series for this lab.")
    print("Environment metadata recorded. Model loading and generation remain untested.")


if __name__ == "__main__":
    main()
