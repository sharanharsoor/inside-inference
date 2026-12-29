def payload(positions, layers, heads, width, byte_width):
    return positions * layers * 2 * heads * width * byte_width

gib = 1024**3
size = payload(2**17, 36, 16, 128, 2)
print(size / gib)                        # 36.0
print(payload(2**17, 72, 8, 128, 2) / gib)  # 36.0
print(36 / 3.75)                         # 9.6
