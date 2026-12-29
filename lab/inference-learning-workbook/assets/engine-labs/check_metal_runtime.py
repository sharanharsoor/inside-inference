"""Learner-run platform selection and one explicit MLX GPU operation."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import mlx.core as mx
    from vllm.platforms import current_platform

    if not mx.metal.is_available():
        raise RuntimeError("MLX reports that Metal is unavailable.")
    matrix = mx.array([[1.0, 2.0], [3.0, 4.0]], dtype=mx.float32)
    result = mx.matmul(matrix, matrix, stream=mx.gpu)
    mx.eval(result)
    values = result.tolist()
    if values != [[7.0, 10.0], [15.0, 22.0]]:
        raise RuntimeError(f"Unexpected matrix product: {values}")
    platform_class = type(current_platform)
    report = {
        "observed_at_utc": datetime.now(timezone.utc).isoformat(),
        "vllm_platform_class": f"{platform_class.__module__}.{platform_class.__name__}",
        "mlx_metal_available": True,
        "requested_matmul_device": "gpu",
        "result": values,
        "matrix_product_matches_expected": True,
        "scope": "Platform registration and one MLX GPU matmul; no model loaded or generation tested",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    print("Saved:", args.output)
    if not platform_class.__module__.startswith("vllm_metal."):
        raise SystemExit("The GPU operation passed, but vLLM selected a different platform. Inspect the report.")
    print("Metal platform selected and tiny MLX GPU operation passed. Model generation remains untested.")


if __name__ == "__main__":
    main()
