"""Small arithmetic models for Phase 7. These do not run an inference engine."""

import argparse
import json
import math


def quantization():
    weights = [-1.0, -0.73, -0.11, 0.0, 0.08, 0.39, 0.66, 1.0]
    rows = []
    for bits in (4, 8):
        maximum = 2 ** (bits - 1) - 1
        scale = max(abs(x) for x in weights) / maximum
        integers = [max(-maximum, min(maximum, round(x / scale))) for x in weights]
        restored = [x * scale for x in integers]
        rows.append({
            "bits": bits,
            "packed_payload_bytes": math.ceil(len(weights) * bits / 8),
            "scale": scale,
            "integers": integers,
            "restored": restored,
            "mean_squared_error": sum((a - b) ** 2 for a, b in zip(weights, restored)) / len(weights),
        })
    return {
        "kind": "arithmetic teaching model, not model quality or kernel speed",
        "assumptions": "one symmetric scale; excludes scales, zero points, packing and alignment overhead",
        "original": weights,
        "rows": rows,
    }


def speculation():
    proposed = 4
    verification_cost = 1.3
    rows = []
    for acceptance in (0.1, 0.4, 0.7, 0.9):
        # A correction token or bonus token is committed in addition to the
        # accepted prefix. Independent, constant acceptance is a toy assumption.
        expected_tokens = sum(acceptance ** i for i in range(proposed + 1))
        for draft_cost in (0.05, 0.2):
            total_cost = verification_cost + proposed * draft_cost
            rows.append({
                "acceptance_probability": acceptance,
                "draft_cost_per_token": draft_cost,
                "expected_committed_tokens": round(expected_tokens, 6),
                "iteration_cost_in_target_token_units": total_cost,
                "modeled_speed_ratio": round(expected_tokens / total_cost, 6),
            })
    return {
        "kind": "expected-value model, not a measured speculative decoder",
        "assumptions": {
            "proposed_tokens": proposed,
            "verification_cost_in_target_token_units": verification_cost,
            "independent_constant_acceptance": True,
            "excludes": "queueing, draft/target overlap, device memory pressure and batch effects",
        },
        "rows": rows,
    }


def transfer():
    layers, kv_heads, head_dim, bytes_per_element, tokens = 24, 8, 128, 2, 8192
    payload = 2 * layers * kv_heads * head_dim * bytes_per_element * tokens
    gib = payload / 2 ** 30
    return {
        "kind": "full-attention uncompressed KV payload estimate, not a transfer benchmark",
        "assumptions": {
            "layers": layers, "kv_heads": kv_heads, "head_dim": head_dim,
            "bytes_per_element": bytes_per_element, "tokens": tokens,
            "excludes": "padding, transport headers, coordination, copies, queuing and topology",
        },
        "bytes": payload,
        "gib": gib,
        "ideal_transfer_seconds": [
            {"effective_gib_per_second": rate, "seconds": gib / rate}
            for rate in (1, 10, 50)
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("quantization", "speculation", "transfer"))
    arguments = parser.parse_args()
    print(json.dumps(globals()[arguments.model](), indent=2))
