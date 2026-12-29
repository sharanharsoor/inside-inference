python3 - "$RUN7/model-lab.json" <<'PY'
import json, sys
for example in json.load(open(sys.argv[1]))["greedy"]:
    print(example["prompt"])
    print("Answer", repr(example["answer"]))
    for index, step in enumerate(example["speculative"]["trace"], 1):
        print(index, repr(step["proposal_text"]), "=>", repr(step["committed_text"]),
              step["action"], "kept", step["matched"], "discarded", step["discarded"])
PY
