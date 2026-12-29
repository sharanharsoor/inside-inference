layers, kv_heads, width, element_bytes = 24, 8, 128, 2
bytes_per_token = 2 * layers * kv_heads * width * element_bytes
state = 8192 * bytes_per_token
print(bytes_per_token, state / 2**20)  # 98304, 768.0
