import json
from pathlib import Path

run = json.loads(Path("inference-results/phase04/batching.json").read_text())
steps = run["engine_steps"]
mixed = [s["step"] for s in steps if s["prefills"] and s["decodes"]]
assert mixed == [5]
assert sum(s["decodes"] == 2 for s in steps) == 23
assert sum(s["decode_positions"] for s in steps) + 2 == 256 + 24
