"""Embed only the two public teaching traces in a portable HTML file."""
import argparse
import json
from pathlib import Path


def compact(data):
    prompts = ["Repeat exactly: The red fox jumps over the brown dog. The red fox jumps over the brown dog.",
               "Explain how a hash table handles collisions."]
    examples = data["greedy"]
    if [item["prompt"] for item in examples] != prompts:
        raise ValueError("The replay uses the two public teaching prompts in their original order.")
    result = []
    for example in examples:
        spec = example["speculative"]
        if spec["ids"] != example["baseline"]["ids"]:
            raise ValueError("Token IDs differ.")
        steps = []
        for step in spec["trace"]:
            steps.append({"draft": step["proposal_tokens"], "target": step["target_greedy_tokens"],
                          "kept": step["matched"], "emit": step["committed_tokens"],
                          "kind": step["action"]})
        result.append({"prompt": example["prompt"], "base": example["baseline"]["calls"],
                       "accepted": spec["accepted"], "proposed": spec["proposed"], "steps": steps})
    return json.dumps(result, separators=(",", ":")).replace("<", r"\u003c")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    template = Path(__file__).with_name("replay.html").read_text()
    opening = '<script type="application/json" id="trace">'
    first = template.index(opening) + len(opening)
    last = template.index("</script>", first)
    content = compact(json.loads(args.evidence.read_text()))
    args.output.write_text(template[:first] + content + template[last:])
