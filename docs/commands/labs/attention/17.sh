"$PHASE3/.venv/bin/python" - <<'PY'
import torch
torch.manual_seed(7)
q, k, v = (torch.randn(1, 2, 4, 8) for _ in range(3))
scores = q @ k.transpose(-2, -1) / (q.shape[-1] ** 0.5)
future = torch.triu(torch.ones(4, 4, dtype=torch.bool), diagonal=1)
scores = scores.masked_fill(future, float("-inf"))
weights = scores.softmax(dim=-1)
output = weights @ v
print("Q/K/V:", q.shape, k.shape, v.shape)
print("Scores and attention weights:", scores.shape, weights.shape)
print("Output:", output.shape)
print("Attention row sums:", weights.sum(dim=-1))
print("First query weights:", weights[0, 0, 0])
PY
