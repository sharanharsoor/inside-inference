"""Pure-Python conceptual block cache. It stores hashes, not real model KV."""
from collections import OrderedDict
import hashlib
import json
import math


class PrefixBlocks:
    def __init__(self, block_size=4, capacity=8):
        self.block_size, self.capacity = block_size, capacity
        self.blocks = OrderedDict()

    def request(self, words, tenant="alice"):
        parent = hashlib.sha256(f"toy-model|tokenizer-v1|fp16|{tenant}".encode()).hexdigest()
        keys = []
        for offset in range(0, len(words) - self.block_size + 1, self.block_size):
            parent = hashlib.sha256(json.dumps([parent, words[offset:offset+self.block_size]]).encode()).hexdigest()
            keys.append(parent)
        hit_blocks = 0
        for key in keys:
            if key not in self.blocks:
                break
            hit_blocks += 1
            self.blocks.move_to_end(key)
        evicted = 0
        for key in keys:
            self.blocks[key] = None
            self.blocks.move_to_end(key)
            while len(self.blocks) > self.capacity:
                self.blocks.popitem(last=False)
                evicted += 1
        return {"tenant": tenant, "tokens_in_toy": len(words),
                "reused_prefix_tokens_in_toy": hit_blocks * self.block_size,
                "unreused_tokens_in_toy": len(words) - hit_blocks * self.block_size,
                "tail_slack_in_toy": math.ceil(len(words)/self.block_size)*self.block_size-len(words),
                "resident_blocks": len(self.blocks), "evicted_blocks_this_request": evicted}


if __name__ == "__main__":
    cache = PrefixBlocks()
    common = "alpha beta gamma delta one two three four red green blue white".split()
    cases = [("cold", common + ["question-A"]),
             ("same-prefix-new-suffix", common + ["question-B"]),
             ("first-token-changed", ["CHANGED"] + common[1:] + ["question-C"]),
             ("other-tenant", common + ["question-D"])]
    for label, words in cases:
        print(json.dumps({"case": label, **cache.request(words, "bob" if label == "other-tenant" else "alice")}))
    for i in range(4):
        cache.request([f"unrelated-{i}-{n}" for n in range(12)])
    print(json.dumps({"case": "original-after-pressure", **cache.request(common + ["question-E"])}))
