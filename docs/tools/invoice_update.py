"""Run or read the six-request invoice update experiment."""

import argparse
import json
import threading
import time
from contextlib import ExitStack, closing
from datetime import datetime, timezone
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

MODES = ("off", "exact", "semantic", "strict", "selective")
CHAT = "/v1/chat/completions"
FIRST = "What is the total on invoice number 17?"
SECOND = "What is the total on invoice number 18?"
FAQ = "What is the shop's return window?"
PROMPTS = (FIRST, SECOND, SECOND, SECOND, FAQ, FAQ)
EXPECTED = ("17.40", "96.10", "96.10", "93.10", "30 days", "30 days")
OPTIONS = {"model": "auto", "stream": False, "temperature": 0, "max_tokens": 32}


def utc():
    return datetime.now(timezone.utc).isoformat()


def check(condition, message):
    if not condition:
        raise SystemExit(message)


class Fixture(BaseHTTPRequestHandler):
    """Answer only this experiment's synthetic questions."""

    def log_message(self, *args):
        pass

    def do_POST(self):
        try:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            prompt = body["messages"][-1]["content"]
            answer = self.server.answers[prompt]
        except (KeyError, IndexError, TypeError, ValueError):
            return self.send_error(400)
        if self.path != CHAT:
            return self.send_error(404)
        self.server.calls.append(
            {
                "utc": utc(),
                "backend": self.server.name,
                "prompt": prompt,
                "answer": answer,
            }
        )
        reply = {
            "id": "chatcmpl-fixture",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": body["model"],
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": answer},
                }
            ],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }
        raw = json.dumps(reply).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


def ask(prompt):
    request = dict(OPTIONS, messages=[{"role": "user", "content": prompt}])
    with closing(HTTPConnection("127.0.0.1", 9199, timeout=30)) as client:
        client.request(
            "POST", CHAT, json.dumps(request), {"Content-Type": "application/json"}
        )
        response = client.getresponse()
        check(response.status == 200, f"Gateway returned HTTP {response.status}.")
        content = json.loads(response.read())["choices"][0]["message"]["content"]
        return {
            "status": response.status,
            "route": response.getheader("x-vsr-selected-decision"),
            "model": response.getheader("x-vsr-selected-model"),
            "source": response.getheader("x-vsr-response-path"),
            "actual": content,
        }


def collect(mode, ledger, calls):
    result = {"mode": mode, "utc": utc(), "options": OPTIONS, "rows": []}
    for number, (prompt, expected) in enumerate(zip(PROMPTS, EXPECTED), 1):
        if number == 4:
            ledger[SECOND] = "93.10"
            result["update_utc"] = utc()
        before = len(calls)
        start = utc()
        reply = ask(prompt)
        visits = calls[before:]
        result["rows"].append(
            dict(
                utc=start,
                completed_utc=utc(),
                prompt=prompt,
                expected=expected,
                correct=reply["actual"] == expected,
                calls=len(visits),
                received_by_backend=visits,
                **reply,
            )
        )
    return result


def validate(result):
    """Check the recorded observations without prescribing a cache policy."""
    rows = result["rows"]
    check(
        result["mode"] in MODES and result["options"] == OPTIONS,
        "Unknown experiment mode or request options.",
    )
    check(len(rows) == 6, "Expected six completed requests.")
    previous = result["utc"]
    for number, (row, prompt, expected) in enumerate(zip(rows, PROMPTS, EXPECTED), 1):
        if number == 4:
            check(
                previous <= result["update_utc"] <= row["utc"],
                "The price must change between requests 3 and 4.",
            )
        check(previous <= row["utc"] <= row["completed_utc"], "Request times disagree.")
        previous = row["completed_utc"]
        check(
            row["prompt"] == prompt and row["expected"] == expected,
            "The prompts or expected values changed.",
        )
        check(
            row["actual"] in EXPECTED and row["correct"] == (row["actual"] == expected),
            "Unexpected reply or incorrect verdict.",
        )
        route, model, backend = (
            ("fallback-route", "fixture-b", "shop")
            if prompt == FAQ
            else ("billing-route", "fixture-a", "ledger")
        )
        check(
            row["status"] == 200 and row["route"] == route,
            f"Unexpected HTTP status or route on request {number}.",
        )
        visits = row["received_by_backend"]
        check(row["calls"] == len(visits), "Backend count disagrees with its log.")
        if row["source"] == "cache":
            check(
                not visits and row["model"] in (None, model),
                "The cache hit disagrees with the backend observations.",
            )
        else:
            check(
                row["source"] == "upstream"
                and row["model"] == model
                and len(visits) == 1,
                "Expected a single visit to the selected backend.",
            )
            visit = visits[0]
            check(
                visit["backend"] == backend
                and visit["prompt"] == prompt
                and visit["answer"] == expected == row["actual"]
                and row["utc"] <= visit["utc"] <= row["completed_utc"],
                "The fixture log disagrees with the gateway reply.",
            )


def run(mode, output):
    check(not output.exists(), "Choose a new output file for this run.")
    check(output.parent.is_dir(), "Create the output directory before starting.")
    ledger = {FIRST: "17.40", SECOND: "96.10"}
    calls = []
    with ExitStack() as stack:
        for port, name, answers in [
            (18001, "ledger", ledger),
            (18002, "shop", {FAQ: "30 days"}),
        ]:
            server = stack.enter_context(HTTPServer(("127.0.0.1", port), Fixture))
            server.name, server.answers, server.calls = name, answers, calls
            threading.Thread(target=server.serve_forever, daemon=True).start()
            stack.callback(server.shutdown)
        result = collect(mode, ledger, calls)
    validate(result)
    with output.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2)
        file.write("\n")
    return result


def cell(row):
    value = "30d" if row["actual"] == "30 days" else row["actual"]
    return (
        value
        + ("*" if row["source"] == "cache" else "")
        + ("" if row["correct"] else "!")
    )


def report(results):
    for result in results:
        validate(result)
    print("Mode        #17     #18     Repeat  Updated FAQ 1   FAQ 2   Calls Right")
    for result in sorted(results, key=lambda item: MODES.index(item["mode"])):
        rows = result["rows"]
        cells = "".join(f"{cell(row):<8}" for row in rows)
        calls = sum(row["calls"] for row in rows)
        right = sum(row["correct"] for row in rows)
        print(f"{result['mode']:<12}{cells}{calls:>4}  {right}/6")
    print("\n* cache hit    ! wrong answer    30d = 30 days")
    print("Invoice 18 should read 96.10 on Repeat and 93.10 on Updated.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True, dest="command")
    live = commands.add_parser(
        "run", help="Use an already configured fresh gateway on 9199."
    )
    live.add_argument(
        "mode", choices=MODES, help="Label only. Configure the gateway first."
    )
    live.add_argument("output", type=Path, help="A new JSON file.")
    offline = commands.add_parser("read", help="Compare saved runs offline.")
    offline.add_argument("files", nargs="+", type=Path)
    args = parser.parse_args()
    if args.command == "run":
        report([run(args.mode, args.output)])
    else:
        report([json.loads(path.read_text(encoding="utf-8")) for path in args.files])
