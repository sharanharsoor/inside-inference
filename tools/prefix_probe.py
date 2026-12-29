"""Reuse a shared token prefix for invoice 18. No number is looked up or generated."""

import argparse
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

ARCHIVE = Path(__file__).resolve().parents[1] / "lab/inference-results"
REVISION = "12fd25f77366fa6b3b4b768ec3050bf629380bac"
FILES = {
    "config.json": "8eb740e8bbe4cff95ea7b4588d17a2432deb16e8075bc5828ff7ba9be94d982a",
    "special_tokens_map.json": "2b7379f3ae813529281a5c602bc5a11c1d4e0a99107aaa597fe936c1e813ca52",
    "tokenizer.json": "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c",
    "tokenizer_config.json": "4ec77d44f62efeb38d7e044a1db318f6a939438425312dfa333b8382dbad98df",
    "vocab.json": "82b84012e3add4d01d12ba14442026e49b8cbbaead1f79ecf3d919784f82dc79",
    "merges.txt": "0b54e8aa4e53d5383e2e4bc635a56b43f9647f7b13832d5d9ecd8f82dac4f510",
    "model.safetensors": "5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c",
}
TOLERANCE = 1e-4


def require(condition, message):
    if not condition:
        raise SystemExit(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def questions():
    return sorted(read(ARCHIVE / "phase02/billsemantic17.json")["ledger"])


def first_difference(a, b):
    require(len(a) == len(b), "Expected two equally long invoice prompts.")
    mismatches = [i for i, pair in enumerate(zip(a, b)) if pair[0] != pair[1]]
    require(len(mismatches) == 1, "Expected a single differing token ID.")
    return mismatches[0]


def measure(lab):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    folder = lab.expanduser().resolve() / "model"
    for name, expected in FILES.items():
        digest = hashlib.sha256()
        with (folder / name).open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        require(digest.hexdigest() == expected, f"Wrong checkpoint file: {name}")

    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(
        folder, local_files_only=True, trust_remote_code=False
    )
    template = read(ARCHIVE / "phase03/tokenization.json")
    require(
        template["revision"] == REVISION
        and tokenizer.chat_template == template["chat_template"],
        "Check the Chapter 3 tokenizer and its template.",
    )
    prompts = []
    for question in questions():
        ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": question}],
            tokenize=True,
            add_generation_prompt=True,
            return_dict=False,
        )
        prompts.append(
            {
                "question": question,
                "ids": ids,
                "pieces": [tokenizer.decode([i]) for i in ids],
            }
        )
    left, right = [item["ids"] for item in prompts]
    shared = first_difference(left, right)
    mark = shared + 1
    require(
        tokenizer.decode([left[mark]]) == "?", "Expected '?' after the changed digit."
    )

    model = (
        AutoModelForCausalLM.from_pretrained(
            folder,
            local_files_only=True,
            trust_remote_code=False,
            use_safetensors=True,
            dtype=torch.float32,
            attn_implementation="eager",
        )
        .to("cpu")
        .eval()
    )

    with torch.inference_mode():
        # Establish independent reference states before mutating either cache.
        cache17 = model(input_ids=torch.tensor([left]), use_cache=True).past_key_values
        full = model(input_ids=torch.tensor([right]), use_cache=True)
        cache18 = full.past_key_values

        def compare(x, y):
            return {
                "same_prefix": torch.equal(x[:, :, :shared], y[:, :, :shared]),
                "mark_max_abs": float((x[:, :, mark] - y[:, :, mark]).abs().max()),
            }

        deltas = [
            {"k": compare(a.keys, b.keys), "v": compare(a.values, b.values)}
            for a, b in zip(cache17.layers, cache18.layers)
        ]

        # A negative crop count discards that many trailing positions.
        # Keep only the part both requests have in common, including the '1'.
        cache17.crop(-(len(left) - shared))
        before = int(cache17.get_seq_length())
        tail = torch.tensor([right[shared:]])
        replay = model(
            input_ids=tail,
            past_key_values=cache17,
            use_cache=True,
            attention_mask=torch.ones((1, len(right)), dtype=torch.long),
        )
        reference = full.logits[0, -1]
        resumed = replay.logits[0, -1]
        torch.testing.assert_close(resumed, reference, atol=TOLERANCE, rtol=TOLERANCE)
        return {
            "observed_at_utc": datetime.now(timezone.utc).isoformat(),
            "model": template["model_id"],
            "revision": REVISION,
            "sha256": FILES,
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "device": "cpu",
            "dtype": "torch.float32",
            "attention": "eager",
            "prompts": prompts,
            "shared_prefix": shared,
            "question_mark_index": mark,
            "layer_deltas": deltas,
            "invoice18": {
                "cache_before": before,
                "input_ids": tail[0].tolist(),
                "cache_after": int(replay.past_key_values.get_seq_length()),
                "full_top_id": int(reference.argmax()),
                "reused_top_id": int(resumed.argmax()),
                "logits_checked": reference.numel(),
                "atol": TOLERANCE,
                "rtol": TOLERANCE,
                "logits_close": True,
                "max_abs_difference": float((resumed - reference).abs().max()),
            },
        }


def report(data):
    require(
        data["revision"] == REVISION and data["sha256"] == FILES,
        "Unexpected checkpoint.",
    )
    a, b = data["prompts"]
    require([a["question"], b["question"]] == questions(), "Invoice questions differ.")
    n = first_difference(a["ids"], b["ids"])
    length = len(b["ids"])
    mark = n + 1
    require(
        n == data["shared_prefix"]
        and mark == data["question_mark_index"]
        and first_difference(a["pieces"], b["pieces"]) == n
        and len(a["pieces"]) == length
        and a["pieces"][mark] == "?"
        and [a["pieces"][n], b["pieces"][n]] == ["7", "8"],
        "Unexpected token alignment.",
    )
    layers = data["layer_deltas"]
    for index, row in enumerate(layers):
        for kind in ("k", "v"):
            delta = row[kind]["mark_max_abs"]
            require(
                row[kind]["same_prefix"] is True
                and math.isfinite(delta)
                and (delta == 0 if index == 0 else delta > 0),
                "Unexpected KV comparison.",
            )
    require(len(layers) == 30, "Unexpected layer count.")
    replay = data["invoice18"]
    require(
        replay["cache_before"] == n
        and replay["input_ids"] == b["ids"][n:]
        and replay["cache_after"] == length
        and replay["full_top_id"] == replay["reused_top_id"]
        and replay["logits_checked"] == 49152
        and replay["logits_close"] is True
        and replay["rtol"] == replay["atol"] == TOLERANCE
        and 0 <= replay["max_abs_difference"] < math.inf,
        "Unexpected replay result.",
    )
    print(
        f"Each chat: {length} tokens. Shared prefix: {n}. Fresh suffix: {length - n}."
    )
    print(
        f"First difference at index {n}: '7' (ID {a['ids'][n]}) vs '8' (ID {b['ids'][n]})."
    )
    print(f"Identical prefix K and V in {len(layers)} layers.")
    print(f"Same '?' at index {mark}, maximum absolute differences:")
    print("Layer          K          V")
    for i in (0, 1, len(layers) - 1):
        print(
            f"{i:>5} {layers[i]['k']['mark_max_abs']:>10.6f} {layers[i]['v']['mark_max_abs']:>10.6f}"
        )
    print(
        f"Invoice 18 top ID: full {replay['full_top_id']}, reused {replay['reused_top_id']}."
    )
    print(
        f"{replay['logits_checked']:,} final logits close. Max difference {replay['max_abs_difference']:.2e}."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    run = sub.add_parser("run")
    run.add_argument("--lab", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    sub.add_parser("read").add_argument("path", type=Path)
    args = parser.parse_args()
    if args.mode == "read":
        report(read(args.path))
        return
    if args.output.exists():
        parser.error("Choose a new output path.")
    data = measure(args.lab)
    report(data)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(data, file, indent=2)
        file.write("\n")


if __name__ == "__main__":
    main()
