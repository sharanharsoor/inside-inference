layers, kv_heads, width = 24, 2, 64
bytes_per_element = 2
per_position = 2 * layers * kv_heads * width * bytes_per_element
assert per_position == 12_288

block_size = 16


def reserved_bytes(positions):
    blocks = (positions + block_size - 1) // block_size
    return blocks * block_size * per_position


assert reserved_bytes(64) == 768 * 1024
assert reserved_bytes(65) == 960 * 1024
