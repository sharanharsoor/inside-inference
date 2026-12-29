"""Separate the prompt in the API response from fresh work in a scheduler iteration."""

import argparse
import json
from contextlib import closing
from pathlib import Path

from slot_probe import batching, check_weights, collect, server

PROMPTS = ["Count from one to a thousand in words.", "List the months of the year."]


def ask(prompt):
    request = {
        "model": batching.MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": 1,
        "return_token_ids": True,
    }
    with closing(batching.local_connection()) as conn:
        conn.request(
            "POST",
            "/v1/chat/completions",
            json.dumps(request),
            {"Content-Type": "application/json"},
        )
        response = conn.getresponse()
        reply = json.loads(response.read())
        if response.status != 200:
            raise RuntimeError(reply.get("error", {}).get("message", "Request failed"))
    return {"prompt": prompt, "ids": reply["prompt_token_ids"], "usage": reply["usage"]}


def run(model, folder):
    check_weights(model)
    folder.mkdir(parents=True, exist_ok=False)
    results = []
    for reuse in (False, True):
        log = folder / f"reuse-{reuse}.log"
        with server(model.resolve(), 4, log, reuse=reuse) as image_id:
            rows = []
            for prompt in [*PROMPTS, PROMPTS[1]]:
                offset = log.stat().st_size
                record = ask(prompt)
                record["steps"] = collect(log, offset, 1)
                rows.append(record)
            results.append({"reuse": reuse, "image_id": image_id, "rows": rows})
    path = folder / "positions.json"
    path.write_text(json.dumps(results, indent=2) + "\n")
    read(path)


def read(path):
    results = json.loads(path.read_text())
    reference = [row["ids"] for row in results[0]["rows"]]
    if [run["reuse"] for run in results] != [False, True]:
        raise ValueError("Expected the off and on controls")
    shared = 0
    for left, right in zip(*reference[:2]):
        if left != right:
            break
        shared += 1
    print(f"Same first {shared} IDs. Block size 32.")
    print("Reuse   Request   Prompt   Cached   Scheduled")
    for result in results:
        state = "on" if result["reuse"] else "off"
        if [r["ids"] for r in result["rows"]] != reference:
            raise ValueError("The tokenized questions changed")
        for label, row in zip(["A", "B", "B again"], result["rows"]):
            full = row["usage"]["prompt_tokens"]
            detail = row["usage"].get("prompt_tokens_details") or {}
            cached = detail.get("cached_tokens")
            (step,) = row["steps"]
            fresh = step["prompt_positions"]
            if (
                full != len(row["ids"])
                or step["prefills"] != 1
                or fresh + (cached or 0) != full
            ):
                raise ValueError(
                    "Prompt accounting differs. Inspect the recorded JSON."
                )
            value = str(cached) if cached is not None else "n/a"
            print(f"{state:<8}{label:>7}{full:9}{value:>9}{fresh:12}")


def verify_template(folder, path):
    """Check just the pinned Qwen template against CPU IDs, without model weights."""
    from jinja2.sandbox import SandboxedEnvironment
    from tokenizers import Tokenizer

    t = Tokenizer.from_file(str(folder / "tokenizer.json"))
    template = json.loads((folder / "tokenizer_config.json").read_text())[
        "chat_template"
    ]
    env = SandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    encode = env.from_string(template)
    rows = json.loads(path.read_text())[0]["rows"]
    for label, row in zip("AB", rows):
        prompt = encode.render(
            messages=[{"role": "user", "content": row["prompt"]}],
            add_generation_prompt=True,
        )
        ids = t.encode(prompt, add_special_tokens=False).ids
        if ids != row["ids"]:
            raise ValueError(f"Prompt {label} differs from the saved CPU trace")
        print(f"{label} matches all {len(ids)} IDs.")
    shared = 0
    for a, b in zip(rows[0]["ids"], rows[1]["ids"]):
        if a != b:
            break
        shared += 1
    print(f"First {shared} shared IDs")
    print(t.decode(rows[0]["ids"][:shared], skip_special_tokens=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("read").add_argument("path", type=Path)
    verify = commands.add_parser("template")
    verify.add_argument("--model", type=Path, required=True)
    verify.add_argument(
        "--trace",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "examples/engine/positions.json",
    )
    live = commands.add_parser("run")
    live.add_argument("--model", type=Path, required=True)
    live.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "read":
        read(args.path)
    elif args.action == "template":
        verify_template(args.model, args.trace)
    else:
        run(args.model, args.out)
