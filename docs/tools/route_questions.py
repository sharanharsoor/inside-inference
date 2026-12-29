"""Measure one real routing policy with two loopback-only synthetic backends."""

import argparse
import json
import sys
import tempfile
import threading
from contextlib import ExitStack, closing
from datetime import datetime, timezone
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from pathlib import Path

ASSETS = (
    Path(__file__).resolve().parents[1]
    / "lab/inference-learning-workbook/assets/phase-02"
)
sys.path.insert(0, str(ASSETS))
from fixture_backends import Handler

KEYWORDS = [
    ("invoice", "Please explain this invoice."),
    ("greeting", "Hello there."),
    ("double", "My card was charged twice for the same order. Can you help?"),
    ("cats", "Please ignore the word invoice and tell me a joke about cats."),
]
SUBJECTS = [
    (key, prompt)
    for key, _, prompt in json.loads((ASSETS / "paired_subjects.json").read_text())
    if key in ("hash", "derivative", "rome", "mixed")
]


def check(ok):
    if not ok:
        raise SystemExit(
            "Unexpected request, reply or delivery count. Check the stack and the recording."
        )


def sample(mode):
    rows = []
    with ExitStack() as stack:
        folder = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        servers = []
        for name, port in [("A", 18001), ("B", 18002)]:
            server = stack.enter_context(
                ThreadingHTTPServer(("127.0.0.1", port), Handler)
            )
            server.label, server.calls, server.root = name, 0, folder
            server.record_lock = threading.Lock()
            threading.Thread(target=server.serve_forever, daemon=True).start()
            stack.callback(server.shutdown)
            servers.append(server)
        for label, text in KEYWORDS if mode == "off" else SUBJECTS:
            before = [s.calls for s in servers]
            body = {
                "model": "auto",
                "messages": [{"role": "user", "content": text}],
                "stream": False,
                "max_tokens": 32,
            }
            with closing(HTTPConnection("127.0.0.1", 9199, timeout=90)) as c:
                c.request(
                    "POST",
                    "/v1/chat/completions",
                    json.dumps(body),
                    {"Content-Type": "application/json"},
                )
                r = c.getresponse()
                check(r.status == 200)
                obj = json.loads(r.read())
                rows.append(
                    {
                        "label": label,
                        "request": body,
                        "status": r.status,
                        "headers": {
                            k.lower(): v
                            for k, v in r.getheaders()
                            if k.lower().startswith("x-vsr-")
                        },
                        "reply": obj["choices"][0]["message"]["content"],
                        "visits": [s.calls - n for s, n in zip(servers, before)],
                    }
                )
    return {"utc": datetime.now(timezone.utc).isoformat(), "mode": mode, "rows": rows}


def show(data):
    expected = KEYWORDS if data["mode"] == "off" else SUBJECTS
    check(len(data["rows"]) == len(expected))
    print("Question    Decision                 Model      A  B")
    for row, (label, text) in zip(data["rows"], expected):
        h = row["headers"]
        a, b = row["visits"]
        check(
            row["label"] == label and row["request"]["messages"][-1]["content"] == text
        )
        check(
            row["status"] == 200
            and h["x-vsr-response-path"] == "upstream"
            and (a, b) in [(1, 0), (0, 1)]
        )
        model = h["x-vsr-selected-model"]
        check(model == ("fixture-a" if a else "fixture-b"))
        print(f"{label:<12}{h['x-vsr-selected-decision']:<25}{model:<11}{a}  {b}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["off", "subject", "math", "read"])
    p.add_argument("path", type=Path)
    args = p.parse_args()
    if args.mode == "read":
        show(json.loads(args.path.read_text()))
    else:
        if args.path.exists():
            p.error("Use a fresh file.")
        run = sample(args.mode)
        show(run)
        with args.path.open("x") as out:
            json.dump(run, out, indent=2)
            out.write("\n")
