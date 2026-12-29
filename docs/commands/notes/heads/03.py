blocks = {"invoice": [(4, 0), (2, 0)], "log": [(0, 1), (0, 3)]}
means = {name: [sum(col) / len(keys) for col in zip(*keys)]
         for name, keys in blocks.items()}
for q in [(1, 0), (0, 1)]:
    score = {name: sum(a*b for a, b in zip(q, key))
             for name, key in means.items()}
    print(q, score, max(score, key=score.get))
