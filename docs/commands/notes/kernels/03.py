def conv(xs, history=(0, 0)):
    older, newer = history
    out = []
    for x in xs:
        out.append(older - 2 * newer + 3 * x)
        older, newer = newer, x
    return out, (older, newer)

def advance(values, state):
    for v in values:
        state = state / 2
        state += (v - state) / 4
    return state

def summary(values):
    a, b = 1, 0
    for v in values:
        a, b = 3 * a / 8, 3 * b / 8 + v / 4
    return a, b

xs = [2, 1, 4, 3, 5, 0, -1]
ys, tail = conv(xs)
assert ys == [6, -1, 12, 2, 13, -7, 2]
initial = 3
expected = advance(ys, initial)

for cut in range(len(xs) + 1):
    left, carry = conv(xs[:cut])
    right, end = conv(xs[cut:], carry)
    assert left + right == ys and end == tail
    a, b = summary(left)
    c, d = summary(right)
    assert c * (a * initial + b) + d == expected

assert conv(xs[3:])[0] != ys[3:]
assert conv(xs[:3] + [99])[0][:3] == ys[:3]
print(ys, expected)
