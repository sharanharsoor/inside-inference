"""Phase 5.1. Compare a dense Qwen KV estimate with saved single-engine metrics."""

import argparse
import json
import math
from pathlib import Path
import re
from datetime import datetime, timezone


def calculate(config, metrics, stream, positions):
    if (config.get("model_type") != "qwen2" or config.get("use_sliding_window")
            or any(t != "full_attention" for t in config.get("layer_types") or [])):
        raise ValueError("This example requires the dense full-attention Qwen2 lab model.")
    rows = [line for line in metrics.splitlines() if line.startswith("vllm:cache_config_info{")]
    if len(rows) != 1:
        raise ValueError("Expected one cache_config_info sample from the Phase 4.9 server.")
    tags = dict(re.findall(r'(\w+)="([^"]*)"', rows[0]))
    if tags.get("cache_dtype") != "auto" or tags.get("enable_prefix_caching") != "False":
        raise ValueError("Expected the Phase 4.9 auto dtype and prefix caching off.")
    layers = config["num_hidden_layers"]
    heads = config["num_attention_heads"]
    kv_heads = config["num_key_value_heads"]
    width = config.get("head_dim") or config["hidden_size"] // heads
    size = int(tags["block_size"])
    budget = int(tags["kv_cache_memory_bytes"])
    blocks = int(tags["num_gpu_blocks"])

    # Two tensors per layer, each with kv_heads vectors of width elements.
    # The Metal run used a BF16 model dtype and auto KV. Check against the pool.
    element_bytes = 2
    per_position = 2 * layers * kv_heads * width * element_bytes
    per_block = per_position * size
    predicted = budget // per_block
    if predicted != blocks or int(tags["kv_cache_size_tokens"]) != blocks * size:
        raise ValueError("Pool geometry differs. Check model, KV dtype and run identity.")

    # This vLLM version reserves one null block in BlockPool.get_usage().
    usable = blocks - 1
    during = stream["during"]
    if during.get("running") != 1 or during.get("waiting") != 0:
        raise ValueError("Expected one active request and no waiting requests.")
    raw = during["kv_fraction"] * usable
    if not math.isclose(raw, round(raw), abs_tol=1e-6) or not 1 <= round(raw) <= usable:
        raise ValueError("Check the full-precision KV fraction and the pool size.")
    active = round(raw)

    examples = []
    for n in positions:
        if not 1 <= n <= min(2048, size * usable):
            raise ValueError("Choose a positive position count within this lab's 2,048 limit.")
        needed = math.ceil(n / size)
        examples.append(dict(positions=n, blocks=needed, unused_slots=needed * size - n,
                             data_KiB=n * per_position / 1024,
                             capacity_KiB=needed * per_block / 1024))
    return {
        "geometry": dict(layers=layers, query_heads=heads, kv_heads=kv_heads, head_dim=width,
                         weight_bits=config.get("quantization", {}).get("bits"),
                         assumed_kv_element_bytes=element_bytes, bytes_per_position=per_position,
                         positions_per_block=size, bytes_per_grouped_block=per_block),
        "pool": dict(budget_bytes=budget, predicted_blocks=predicted, reported_blocks=blocks,
                     usable_blocks=usable, budget_remainder_bytes=budget % per_block),
        "snapshot": dict(kv_fraction=during["kv_fraction"], inferred_active_blocks=active,
                         assigned_KiB=active * per_block / 1024, exact_occupied_slots=None),
        "calculated_examples": examples,
        "dense_KV_MiB_at_2048": {"one_sequence": per_position * 2048 / 2**20,
                                 "four_without_sharing": 4 * per_position * 2048 / 2**20},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lab", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True, help="Saved Phase 4.9 run directory")
    parser.add_argument("--positions", type=int, nargs="+", default=[38, 48, 49, 64, 65, 80])
    args = parser.parse_args()
    try:
        model = args.lab / "models/qwen05-mlx/config.json"
        report = calculate(json.loads(model.read_text()),
                           (args.run / "metrics-before.txt").read_text(),
                           json.loads((args.run / "cancellation/disconnect.json").read_text()),
                           args.positions)
        report["source_run"] = args.run.name
        folder = args.lab / "evidence/kv"
        folder.mkdir(exist_ok=True, parents=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        path = folder / f"phase51-{stamp}.json"
        with path.open("x") as file:
            json.dump(report, file, indent=2)
            file.write("\n")
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))

    geometry, pool, sample = report["geometry"], report["pool"], report["snapshot"]
    print(f"Qwen | {geometry['layers']} layers | {geometry['query_heads']} Q heads | "
          f"{geometry['kv_heads']} KV heads | head width {geometry['head_dim']}")
    print(f"Assuming 2 bytes/KV element | {geometry['bytes_per_position']/1024:g} KiB/position | "
          f"{geometry['bytes_per_grouped_block']/1024:g} KiB/grouped block")
    print(f"Pool | predicted {pool['predicted_blocks']} | recorded {pool['reported_blocks']} "
          f"| usable {pool['usable_blocks']}")
    print(f"Phase 4.9 snapshot | {sample['inferred_active_blocks']} active blocks inferred "
          f"| {sample['assigned_KiB']:g} KiB assigned | exact fill unknown")
    print("\nCalculated examples for one sequence, with no shared or lookahead slots")
    print("Positions   Blocks   Empty slots   Data KiB   Capacity KiB")
    for r in report["calculated_examples"]:
        print(f"{r['positions']:9} {r['blocks']:8} {r['unused_slots']:13} "
              f"{r['data_KiB']:10g} {r['capacity_KiB']:14g}")
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
