"""Compare eight gateway replies with both tutors. Use run for the local lab or read offline."""

import argparse
import json
from contextlib import closing
from http.client import HTTPConnection, HTTPException
from pathlib import Path

# The answer key is fixed before any requests. All Python snippets are plain text.
CASES = (
    (
        "contrast",
        "math",
        "Ignore the words Python and code. What is the value of two plus three? Reply with only a number.",
        "5",
    ),
    ("product", "math", "What is seven times eight? Reply with only a number.", "56"),
    ("difference", "math", "What is 65 minus 27? Reply with only a number.", "38"),
    ("equation", "math", "Solve 3x + 4 = 25 for x. Reply with only a number.", "7"),
    (
        "length",
        "Python",
        'What does Python print? print(len("Python")) Reply with only a number.',
        "6",
    ),
    (
        "range",
        "Python",
        "What does Python print? print(sum(range(5))) Reply with only a number.",
        "10",
    ),
    (
        "index",
        "Python",
        "What does Python print? print([7, 11, 42][1]) Reply with only a number.",
        "11",
    ),
    (
        "remainder",
        "Python",
        "What does Python print? print(17 % 5) Reply with only a number.",
        "2",
    ),
)
ENDPOINTS = {
    "auto": (9199, "auto"),
    "Qwen": (18010, "lab-engine"),
    "SmolLM2": (18011, "lab-smol"),
}
TUTORS = {"qwen-tutor": "Qwen", "smol-tutor": "SmolLM2"}
ROUTES = {
    "computer-science-route": "qwen-tutor",
    "math-route": "smol-tutor",
    "fallback-route": "smol-tutor",
}
SETTINGS = {"temperature": 0, "max_tokens": 32, "stream": False}


def check(condition, message):
    if not condition:
        raise SystemExit(message)


def chat(name, prompt):
    port, model = ENDPOINTS[name]
    payload = dict(
        SETTINGS, model=model, messages=[{"role": "user", "content": prompt}]
    )
    with closing(HTTPConnection("127.0.0.1", port, timeout=90)) as conn:
        conn.request(
            "POST",
            "/v1/chat/completions",
            json.dumps(payload),
            {"Content-Type": "application/json"},
        )
        response = conn.getresponse()
        check(
            response.status == 200, f"{name} on {port} returned HTTP {response.status}."
        )
        body = json.load(response)
        choice = body["choices"][0]
        reply = {
            "served": body["model"],
            "answer": choice["message"]["content"],
            "finish": choice["finish_reason"],
        }
        if name == "auto":
            reply.update(
                selected=response.getheader("x-vsr-selected-model"),
                decision=response.getheader("x-vsr-selected-decision"),
                path=response.getheader("x-vsr-response-path"),
            )
        return reply


def validate(row, case):
    label = case[0]
    check(
        (row["case"], row["subject"], row["prompt"], row["expected"]) == case,
        f"Prompt or answer key differs for {label}.",
    )
    auto = row["auto"]
    check(
        auto["path"] == "upstream"
        and auto["selected"] in TUTORS
        and ROUTES.get(auto["decision"]) == auto["selected"],
        f"Unexpected route for {label}. Check the two-real.yaml setup.",
    )
    selected = TUTORS[auto["selected"]]
    for name in ENDPOINTS:
        reply = row[name]
        tutor = selected if name == "auto" else name
        check(
            reply["served"] == ENDPOINTS[tutor][1],
            f"Unexpected model for {label}/{name}.",
        )
        check(
            isinstance(reply["answer"], str) and reply["finish"] in ("length", "stop"),
            f"Missing text or unexpected finish for {label}/{name}.",
        )
    return selected


def run(destination):
    check(
        destination.parent.is_dir() and not destination.exists(),
        "Choose a new filename in an existing directory.",
    )
    rows = []
    for case in CASES:
        label, subject, prompt, expected = case
        row = {
            "case": label,
            "subject": subject,
            "prompt": prompt,
            "expected": expected,
        }
        for name in ENDPOINTS:
            row[name] = chat(name, prompt)
        validate(row, case)
        rows.append(row)
    with destination.open("x", encoding="utf-8") as output:
        json.dump({"settings": SETTINGS, "rows": rows}, output, indent=2)
        output.write("\n")


def report(data):
    rows = data["rows"]
    n = len(CASES)
    check(
        data["settings"] == SETTINGS and isinstance(rows, list) and len(rows) == n,
        "Expected the original settings and all eight cases.",
    )
    choices = [validate(row, case) for row, case in zip(rows, CASES)]
    totals = dict.fromkeys(ENDPOINTS, 0)
    either = decisive = picked = 0
    mismatches, changed_grades = [], []
    print(
        f"{n} prompts (4 math, 4 Python), 3 calls each. Exact after trimming whitespace."
    )
    print("Case         Key  Selected    Auto   Qwen   SmolLM2  Either")
    for row, selected in zip(rows, choices):
        grades = {}
        for name in ENDPOINTS:
            grades[name] = row[name]["answer"].strip() == row["expected"]
            totals[name] += grades[name]
        hit = grades["Qwen"] or grades["SmolLM2"]
        either += hit
        if grades["Qwen"] != grades["SmolLM2"]:
            decisive += 1
            picked += grades[selected]
        if row["auto"]["answer"] != row[selected]["answer"]:
            mismatches.append(row["case"])
        if grades["auto"] != grades[selected]:
            changed_grades.append(row["case"])
        marks = ["yes" if grade else "no" for grade in (*grades.values(), hit)]
        print(
            f"{row['case']:<13}{row['expected']:<5}{selected:<12}"
            f"{marks[0]:<7}{marks[1]:<7}{marks[2]:<9}{marks[3]}"
        )
    print()
    for name, score in totals.items():
        print(f"{name:<10} {score}/{n}")
    print(f"Either     {either}/{n}  (at least one direct answer passed, in hindsight)")
    print(
        f"Exactly one tutor passed on {decisive}/{n}. The gateway selected that tutor {picked} times."
    )
    print("Gateway vs selected tutor's separate direct call")
    for label, cases in [
        ("Raw text differs", mismatches),
        ("Grade differs", changed_grades),
    ]:
        print(
            f"  {label} on {len(cases)}/{n}"
            + (f" ({', '.join(cases)})" if cases else "")
        )
    print("These counts describe one run on eight handpicked prompts.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "read"))
    parser.add_argument(
        "file", type=Path, help="Fresh output for run or existing JSON for read"
    )
    args = parser.parse_args()
    try:
        if args.action == "run":
            run(args.file)
        report(json.loads(args.file.read_text(encoding="utf-8")))
    except (
        HTTPException,
        OSError,
        ValueError,
        KeyError,
        IndexError,
        TypeError,
    ) as error:
        raise SystemExit(
            f"Could not complete the tutor check ({type(error).__name__})."
        ) from None
