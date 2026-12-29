"""Measure retention before and after distinct requests on a dedicated engine."""
import json
import os
from pathlib import Path
import prefix_compare as probe

def main():
    target = Path(os.environ["PRESSURE_DIR"])
    values = probe.parse_metrics(probe.fetch("/metrics"), "on")
    probe.require(values["prompt_n"] == values["running"] == values["waiting"] == 0, "Expected a fresh idle server")
    plan = dict(probe.prompts(probe.tokenize))
    probe.LIMIT = 8
    base, second = plan["01-cold"], plan["01-warm"]
    batch = [("seed", base), ("confirm", second)]
    for i in range(12):
        marker = probe.tokenize(" " + chr(65 + i))
        prompt = marker + probe.tokenize("".join(f"Case{i} record{j} holds a small object. " for j in range(70)) + "\nSummarize in six words.")
        assert len(prompt) + probe.LIMIT <= 2048
        batch.append((f"distractor-{i:02}", prompt))
    assert len({tuple(ids[:16]) for label, ids in batch[2:]} | {tuple(base[:16])}) == 13
    batch.extend([("probe", base), ("reseed-check", second)])
    target.mkdir(parents=True, exist_ok=False)
    rows = []
    for label, ids in batch:
        row=probe.measure_one(target,"on",label,ids)
        rows.append(row)
        print(label,row["tokens"],row["prefix_hits"],row["computed"],round(row["server_ttft_ms"],2),flush=True)
    summary=dict(rows=rows, distractor_positions=sum(r['computed'] for r in rows[2:-2]),budget=int(os.environ["PHASE54_BYTES"]))
    probe.save(target / "summary.json", summary)

if __name__ == "__main__":
    main()
