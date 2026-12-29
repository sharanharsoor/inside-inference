"""Check exact Qwen prefix boundaries in SGLang's simulated tree, without model weights."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

from tokenizers import Tokenizer
from radix_walk import RadixCache, lookup, insert
from probes import prompts, write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    tokenizer_file = args.model / "tokenizer.json"
    tok = Tokenizer.from_file(str(tokenizer_file))
    plan = prompts(lambda s: tok.encode(s, add_special_tokens=False).ids)
    evidence = dict(
        scope="SGLang RadixCache.create_simulated, unlimited CPU slots, prompt IDs only",
        tokenizer_sha256=sha256(tokenizer_file.read_bytes()).hexdigest(),
        prompt_plan_sha256=sha256(json.dumps(plan).encode()).hexdigest(),
        rows=[],
    )
    for page, disabled in [(1, False), (32, False), (1, True)]:
        cache = RadixCache.create_simulated(disable=disabled, page_size=page)
        next_slot = 1
        for name, ids in plan:
            matched = lookup(cache, ids)
            hits = matched.device_prefix_len
            expected = 1024 if name.endswith("-warm") and not disabled else 0
            assert hits == expected
            old_slots = cache.path_device_indices(matched.last_device_node).tolist() if hits else []
            new = len(ids) - hits
            result = insert(cache, ids, old_slots + list(range(next_slot, next_slot + new)))
            assert result.prefix_len == hits
            next_slot += new
            evidence["rows"].append({"mode": "off" if disabled else "on", "page":page, "label":name,
                                     "tokens":len(ids), "hits":hits, "indexed":cache.total_size()})
        print(f"disabled={disabled} page={page} validated {len(plan)} prefixes")
    args.out.mkdir(exist_ok=True, parents=True)
    write(args.out, "radix-replay", evidence)


if __name__ == "__main__":
    main()
