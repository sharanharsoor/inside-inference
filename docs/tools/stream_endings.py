"""Read a synthetic stream from Chapter 9 at five different cut points.

The default path checks the saved events with the standard library. The optional
--sdk switch repeats the experiment in memory with the pinned Python decoder.
There is no HTTP client, network request, API key, tokenizer or model here.
"""

import argparse
import json
import sys
from pathlib import Path

PIN = "3.72.0"
RECORD = Path(__file__).resolve().parents[1] / "examples/capstone/usage/endings.json"


def fixtures():
    # Keep only the fields needed to tell the events apart. Counts are invented.
    def event(choice, usage=None):
        obj = {"choices": [choice] if choice else [], "usage": usage}
        return "data: " + json.dumps(obj, separators=(",", ":")) + "\n\n"

    text = event({"index": 0, "delta": {"content": "ok"}, "finish_reason": None})
    stop = text + event({"index": 0, "delta": {}, "finish_reason": "stop"})
    count = stop + event(None, {"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20})
    return {
        "After text": text,
        "After stop": stop,
        "After one LF": count[:-1],
        "After two LFs": count,
        "After [DONE]": count + "data: [DONE]\n\n",
    }


def inspect_events(events):
    text, finish, total, done = "", None, None, False
    for data in events:
        if done:
            raise ValueError("Unexpected event after [DONE]")
        if data == "[DONE]":
            done = True
            continue
        payload = json.loads(data)
        for choice in payload["choices"]:
            text += choice["delta"].get("content", "")
            finish = choice.get("finish_reason") or finish
        if payload["usage"] is not None:
            total = payload["usage"]["total_tokens"]
    return text, finish, total, done


def capture():
    from importlib.metadata import version

    if version("openai") != PIN:
        raise RuntimeError(f"This demonstration needs openai=={PIN}")
    from openai._streaming import SSEDecoder

    rows = []
    for label, payload in fixtures().items():
        raw = payload.encode("utf-8")
        # Identical bytes, two different ways to hand them to the reader.
        whole = [e.data for e in SSEDecoder().iter_bytes(iter([raw]))]
        pieces = (raw[i:i + 1] for i in range(len(raw)))
        small = [e.data for e in SSEDecoder().iter_bytes(pieces)]
        if small != whole:
            raise ValueError(f"Chunking changed {label}")
        rows.append({"cut": label, "bytes": len(raw), "events": whole})
    return {
        "input": "Synthetic LF-delimited event stream. Counts are illustrative.",
        "python": sys.version.split()[0],
        "openai": PIN,
        "same_events_one_byte_at_a_time": True,
        "rows": rows,
    }


def show(data):
    if data["openai"] != PIN or data["same_events_one_byte_at_a_time"] is not True:
        raise ValueError("Unexpected decoder or byte-boundary control")
    rows = data["rows"]
    if [row["cut"] for row in rows] != list(fixtures()):
        raise ValueError("Unexpected order or missing cut")
    print("Cut                Text   Finish   Total   [DONE]")
    for row in rows:
        payload = fixtures()[row["cut"]]
        # Only for this one-data-line, LF-only fixture. Pending data at EOF
        # has no terminating empty line and therefore yields no event.
        expected = [entry.removeprefix("data: ") for entry in payload.split("\n\n")[:-1]]
        if len(payload.encode()) != row["bytes"] or row["events"] != expected:
            raise ValueError(f"Event mismatch at {row['cut']}")
        text, finish, total, done = inspect_events(row["events"])
        value = "-" if total is None else str(total)
        print(f"{row['cut']:<18} {text:<6} {finish or '-':<8} {value:>5}   {'yes' if done else 'no'}")
    print("Same events one byte at a time in all five cases.")


def replay():
    show(json.loads(RECORD.read_text(encoding="utf-8")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--sdk", action="store_true", help="exercise the pinned decoder")
    mode.add_argument("--record", action="store_true", help="print new SDK observations as JSON")
    args = parser.parse_args()
    if args.record:
        print(json.dumps(capture(), indent=2))
    elif args.sdk:
        current = capture()
        show(current)
        if current["rows"] != json.loads(RECORD.read_text(encoding="utf-8"))["rows"]:
            raise SystemExit("SDK observations differ from the book")
    else:
        replay()
