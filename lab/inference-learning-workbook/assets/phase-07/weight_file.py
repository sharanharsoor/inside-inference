"""Read the Phase 4 checkpoint header and compare weights with estimated KV payload."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import struct


def account(model):
    config = json.loads((model / "config.json").read_text())
    target = model / "model.safetensors"
    size = target.stat().st_size
    with target.open("rb") as stream:
        length = struct.unpack("<Q", stream.read(8))[0]
        if length > min(size - 8, 10_000_000):
            raise ValueError("Check the model file and header length.")
        header = json.loads(stream.read(length))
    header.pop("__metadata__", None)
    bits = config["quantization"]["bits"]
    group = config["quantization"]["group_size"]
    if (bits, group) != (4, 64):
        raise ValueError("This example expects the 4-bit, group-64 MLX snapshot.")
    sizes = Counter()
    cursor = 0
    for name, row in sorted(header.items(), key=lambda item: item[1]["data_offsets"][0]):
        begin, end = row["data_offsets"]
        if begin != cursor or end < begin:
            raise ValueError("Invalid tensor offsets.")
        cursor = end
        if row["dtype"] == "U32" and name.endswith(".weight"):
            category = "packed_weights"
            expected_shape = [row["shape"][0], row["shape"][1] * 32 // bits // group]
            for suffix in ("scales", "biases"):
                partner = header[name.rsplit(".", 1)[0] + "." + suffix]
                if partner["shape"] != expected_shape or partner["dtype"] != "F16":
                    raise ValueError("Unexpected group metadata layout.")
        elif name.endswith(".scales"):
            category = "scales"
        elif name.endswith(".biases"):
            category = "group_biases"
        else:
            category = "other_parameters"
        if math.prod(row["shape"]) * {"U32": 4, "F16": 2}[row["dtype"]] != end - begin:
            raise ValueError("Unexpected tensor size.")
        sizes[category] += end - begin
    sizes["header_and_length"] = length + 8
    if sum(sizes.values()) != size:
        raise ValueError("Accounted bytes do not match the file size.")
    packed_count = sizes["packed_weights"] * 8 // bits
    metadata_bytes = sizes["scales"] + sizes["group_biases"]
    kv_heads = config["num_key_value_heads"]
    layers = config["num_hidden_layers"]
    head_dim = config["hidden_size"] // config["num_attention_heads"]
    kv_bytes = 2 * layers * kv_heads * head_dim * 2
    return {
        "scope": "One safetensors file. Header and file size checked. No tensor data or timing read.",
        "file_bytes": size, "file_components": dict(sizes), "tensors": len(header),
        "bits": bits, "group_size": group, "packed_weight_count": packed_count,
        "bits_per_packed_weight_with_group_metadata": bits + 8 * metadata_bytes / packed_count,
        "first_query_weight": header["model.layers.0.self_attn.q_proj.weight"],
        "kv_assumptions": {"layers": layers, "kv_heads": kv_heads, "head_dim": head_dim,
                           "bytes_per_element": 2, "bytes_per_token": kv_bytes,
                           "layout": "Dense K and V, no padding or sharing, 10 GiB/s assumed"},
        "ideal_transfer": [
            {"positions": n, "payload_bytes": n * kv_bytes,
             "payload_MiB": n * kv_bytes / (2 ** 20),
             "payload_ms": n * kv_bytes / (10 * 2 ** 30) * 1000}
            for n in (64, 65, 1024, 2048)
        ]
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    print(json.dumps(account(parser.parse_args().model), indent=2))
