import json
from pathlib import Path

path = Path("inference-results/phase09/pool-real.json")
trial = json.loads(path.read_text())["runs"][1]
trace = trial["trace"]
uid = trial["answer"]["id"].removeprefix("chatcmpl-")
assert uid in trace["front"]
assert uid == trace["router"]["request_id"] == trace["picker"]["request_id"]
server = trace["picker"]["upstream"]
assert server == trace["picker"]["target"]
for stage in ("queued", "after_answer"):
    print(stage, server, trial[stage][server]["generation_tokens_total"])
