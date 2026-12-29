from math import exp, sqrt

keys = [(1, 0), (0, 1)]
values = [(10, 0), (0, 20)]
queries = [(sqrt(2), 0), (0, sqrt(2)), (0, 0)]

for q in queries:
    scores = [sum(x*y for x, y in zip(q, k)) / sqrt(2) for k in keys]
    mass = [exp(s - max(scores)) for s in scores]
    weights = [p / sum(mass) for p in mass]
    result = [sum(w*v for w, v in zip(weights, col)) for col in zip(*values)]
    print(' '.join(f'{n:.3f}' for n in weights + result))
