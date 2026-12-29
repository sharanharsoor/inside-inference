"""Learner-run native CPU dependency check; does not load a model or use a service."""

from __future__ import annotations

import importlib.metadata
import importlib.util
import json
import platform
import sys


def main() -> None:
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise SystemExit("This teaching environment expects native macOS ARM64 Python.")
    if sys.version_info[:2] != (3, 12):
        raise SystemExit("Use the separate Python 3.12 lab environment.")

    expected = {
        "torch": "2.12.1",
        "torchvision": "0.27.1",
        "transformers": "5.17.0",
        "accelerate": "1.16.0",
        "safetensors": "0.8.0",
    }
    versions = {name: importlib.metadata.version(name) for name in expected}
    print(json.dumps({"python": platform.python_version(), "platform": platform.platform(),
                      "packages": versions}, indent=2), flush=True)
    for name, version in expected.items():
        if versions[name] != version:
            raise SystemExit(f"Unexpected {name} version: expected {version}, got {versions[name]}")

    gpu_only = [name for name in ("fla", "causal_conv1d", "mamba_ssm")
                if importlib.util.find_spec(name) is not None]
    if gpu_only:
        raise SystemExit("Use the fresh CPU lab venv without GPU kernel packages: "
                         + ", ".join(gpu_only))

    import cv2
    import torch
    import torchvision
    import transformers
    from PIL import Image

    _ = (cv2.__version__, torchvision.__version__, transformers.__version__, Image)
    with torch.inference_mode():
        values = torch.ones((2, 2), device="cpu", dtype=torch.bfloat16)
        result = values @ values
    if result.tolist() != [[2.0, 2.0], [2.0, 2.0]]:
        raise SystemExit("Unexpected result from the tiny CPU BF16 matrix operation.")
    print(json.dumps({"cpu_bf16_matmul": {"device": str(result.device),
                      "dtype": str(result.dtype), "result": result.tolist()}}, indent=2))
    print("Dependency imports and one tiny CPU BF16 operation passed.")
    print("No model weights, custom model code or inference service were loaded.")
    print("The complete Decision model is not tested by this check.")


if __name__ == "__main__":
    main()
