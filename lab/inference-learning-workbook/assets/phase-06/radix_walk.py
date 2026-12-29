"""Run SGLang v1.0.1's Python radix tree with synthetic slot IDs on CPU."""
from __future__ import annotations
import argparse
from array import array
from importlib.metadata import version
import json
from pathlib import Path

import torch
from sglang.srt.mem_cache.radix_cache import (
    EvictParams, InsertParams, MatchPrefixParams, RadixCache, RadixKey,
)


class Recorder:
    """Record the ranges handed back to a simulated allocator."""
    device = "cpu"
    page_size = 1

    def __init__(self):
        self.freed = []

    def free_segment(self, indices, start_pos):
        assert start_pos == 0
        self.freed.append(indices.tolist())


def key(tokens, namespace="blue"):
    return RadixKey(token_ids=array("q", tokens), extra_key=namespace)


def lookup(cache, tokens, namespace="blue"):
    return cache.match_prefix(MatchPrefixParams(key=key(tokens, namespace)))


def insert(cache, tokens, slots):
    return cache.insert(InsertParams(key=key(tokens), value=torch.tensor(slots, device="cpu")))


def inspect():
    recorder = Recorder()
    tree = RadixCache.create_simulated(mock_allocator=recorder)
    a, b = [10, 20, 30, 40, 50], [10, 20, 30, 60, 70]
    rows = []

    def record(action, **details):
        data = {"action": action, "indexed": tree.total_size(),
                "protected": tree.protected_size(), "evictable": tree.evictable_size(),
                **details}
        assert data["protected"] + data["evictable"] == data["indexed"]
        rows.append(data)

    assert lookup(tree, a).device_prefix_len == 0
    insert(tree, a, [101, 102, 103, 104, 105])
    record("insert A", hit=0)
    prefix = lookup(tree, b)
    slots = tree.path_device_indices(prefix.last_device_node).tolist()
    assert prefix.device_prefix_len == 3 and slots == [101, 102, 103]
    record("look up B", hit=3, slots=slots)
    assert insert(tree, b, slots + [106, 107]).prefix_len == 3
    assert tree.total_size() == 7
    record("insert B tail", new_slots=[106, 107])
    changed = lookup(tree, [11, *a[1:]]).device_prefix_len
    other_space = lookup(tree, a, "orange").device_prefix_len
    assert changed == other_space == 0
    record("negative controls", early_change=changed, other_namespace=other_space)
    end_a = lookup(tree, a).last_device_node
    tree.inc_lock_ref(end_a)
    assert tree.protected_size() == 5
    record("pin A")
    evicted = tree.evict(EvictParams(num_tokens=1)).num_tokens_evicted
    assert recorder.freed == [[106, 107]] and evicted == 2
    record("request one slot", freed=recorder.freed[0])
    hits = [lookup(tree, ids).device_prefix_len for ids in [a, b]]
    assert hits == [5, 3]
    record("look up both again", hit_A=hits[0], hit_B=hits[1])
    tree.dec_lock_ref(end_a)
    record("release A")
    assert tree.evict(EvictParams(num_tokens=5)).num_tokens_evicted == 5
    assert tree.total_size() == 0
    record("evict remaining slots", freed=recorder.freed[1:])
    page_hits = {}
    for page in [1, 2, 4]:
        other = RadixCache.create_simulated(page_size=page)
        insert(other, a, [101, 102, 103, 104, 105])
        page_hits[str(page)] = lookup(other, b).device_prefix_len
    assert list(page_hits.values()) == [3, 2, 0]
    return {"scope":"SGLang RadixCache.create_simulated with CPU integer slots and a recording allocator",
            "sglang": version("sglang"), "torch": version("torch"),
            "A": a, "B": b, "events": rows, "prefix_hits_by_page_size": page_hits}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = inspect()
    with args.output.open("x") as fh:
        print(json.dumps(report, indent=2), file=fh)
    for row in report["events"]:
        print(json.dumps(row))
    print("Prefix hits by page size", report["prefix_hits_by_page_size"])
