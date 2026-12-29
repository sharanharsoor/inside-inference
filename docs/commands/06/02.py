end_a = lookup(tree, a).last_device_node
tree.inc_lock_ref(end_a)
try:
    result = tree.evict(EvictParams(num_tokens=1))
    assert result.num_tokens_evicted == 2
    assert lookup(tree, a).device_prefix_len == 5
    assert lookup(tree, b).device_prefix_len == 3
finally:
    tree.dec_lock_ref(end_a)
