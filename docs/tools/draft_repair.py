"""Follow a wrong guess through one CPU cache. Save probabilities, never weights."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT / "lab/inference-learning-workbook/assets"
SOURCE = ROOT / "lab/inference-results/phase07/cached-draft.json"
DEFAULT = ROOT / "examples/draft/repair.json"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def run(phase3):
    sys.path[:0] = [str(LAB / "phase-05"), str(LAB / "phase-07")]
    from transfer import identity, load_model
    from verification import propose, verify_greedy
    import torch
    from transformers import DynamicCache

    archive = json.loads(SOURCE.read_text())
    key, tokenizer, prefix = identity(phase3)
    for name in ["config_sha256", "weights_sha256"]:
        require(key[name] == archive["identity"][name], "Unexpected model file")
    ref = archive["cases"][1]
    require(prefix == ref["prefix"], "Chat IDs changed")
    known = prefix + ref["expected"][:3]
    draft = propose(known, 4)
    if tokenizer.eos_token_id in draft:
        draft = draft[: draft.index(tokenizer.eos_token_id)]
    require(
        draft == ref["trials"][0]["draft"]["trace"][3]["draft"], "Different guesses"
    )
    correction, forced = ref["expected"][3:5]
    model = load_model(phase3)

    def feed(cache, tokens):
        return model(
            input_ids=torch.tensor([tokens]), past_key_values=cache, use_cache=True
        ).logits[0]

    def distance(x, y):
        return float((x.softmax(-1) - y.softmax(-1)).abs().sum() / 2)

    def describe(x):
        i = int(x.argmax())
        return {
            "id": i,
            "text": tokenizer.decode([i]),
            "probability": float(x.softmax(-1)[i]),
        }

    with torch.inference_mode():
        # Independent clean references, one for each possible history.
        clean = {}
        for name, token in [("corrected", correction), ("stale", draft[0])]:
            clean[name] = model(
                input_ids=torch.tensor([known + [token, forced]]), use_cache=False
            ).logits[0, -2:]

        rows = []
        for name in ("corrected", "stale"):
            cache = DynamicCache(config=model.config)
            feed(cache, known[:-1])
            scores = feed(cache, known[-1:] + draft)
            actual, kept, action = verify_greedy(draft, scores.argmax(-1).tolist())
            require(
                (actual, kept, action) == ([correction], 0, "correction"), "New branch"
            )
            provisional = cache.get_seq_length()
            if name == "corrected":
                cache.crop(-len(draft))
                first = feed(cache, [correction])[-1]
            else:
                # Deliberate fault. Leave the first rejected guess in the slot
                # where the caller says it has already written the correction.
                cache.crop(1 - len(draft))
                first = scores[1]
            before = cache.get_seq_length()
            # Feed the SAME token to both caches, even if the stale one
            # preferred something else. This isolates the effect of old KV.
            last = feed(cache, [forced])[-1]
            pair = torch.stack([first, last])
            torch.testing.assert_close(
                pair.softmax(-1), clean[name].softmax(-1), atol=1e-5, rtol=1e-4
            )
            gap = [distance(x, y) for x, y in zip(pair, clean["corrected"])]
            rows.append(
                {
                    "path": name,
                    "provisional": provisional,
                    "before_common_input": before,
                    "after_common_input": cache.get_seq_length(),
                    "first": describe(first),
                    "last": describe(last),
                    "tv_from_corrected": gap,
                    "max_abs_probability_error_vs_own_full_replay": float(
                        (pair.softmax(-1) - clean[name].softmax(-1)).abs().max()
                    ),
                }
            )
        return {
            "scope": "One deliberate stale cache in an isolated CPU process.",
            "identity": {
                k: v for k, v in key.items() if k not in ("tensor_shape", "prefix_ids")
            },
            "prompt_ids": prefix,
            "known_answer": tokenizer.decode(known[len(prefix) :]),
            "proposal": draft,
            "correction": tokenizer.decode([correction]),
            "stale": tokenizer.decode(draft[:1]),
            "forced": tokenizer.decode([forced]),
            "rows": rows,
        }


def report(data):
    rows = data["rows"]
    require([r["path"] for r in rows] == ["corrected", "stale"], "Missing control")
    print("Same start", repr(data["known_answer"]), "then one different slot")
    for row in rows:
        name = row["path"]
        token = data["correction" if name == "corrected" else "stale"]
        require(
            (row["provisional"], row["before_common_input"], row["after_common_input"])
            == (44, 42, 43),
            "Length changed",
        )
        print(f"42 cached  last {token!r:11} predicts {row['first']['text']!r}")
    print("Feed both", repr(data["forced"]), "as position 43")
    for r in rows:
        require(
            r["max_abs_probability_error_vs_own_full_replay"] < 1e-4, "Control failed"
        )
        print(
            f"{r['path']:9}  next {r['last']['text']!r:13}  TV from clean {r['tv_from_corrected'][1]:.5f}"
        )
    print("Both agree with a fresh pass over their own history.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="mode", required=True)
    read = subs.add_parser("read")
    read.add_argument("record", type=Path, nargs="?", default=DEFAULT)
    fresh = subs.add_parser("run")
    fresh.add_argument("--phase3", required=True, type=Path)
    fresh.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.mode == "run":
        result = run(args.phase3)
        report(result)
        with args.output.open("x") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")
    else:
        report(json.loads(args.record.read_text()))
