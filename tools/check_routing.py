"""Check Chapter 2 against the offline readers and their saved inputs."""

import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

from invoice_update import MODES
from markdown_it import MarkdownIt

EXAMPLES = Path("examples/routing")
POLICIES = {"keywords": "off", "subject": "subject", "math": "math"}


def check_examples(updates, fail):
    # The individual readers validate each run. Also check the file labels,
    # the paired inputs and the fixture's independent per-server reply count.
    if {path.stem for path in updates} != {f"update-{mode}" for mode in MODES}:
        fail("Chapter 2 needs one invoice run per mode")
    for path in updates:
        run = json.loads(path.read_text(encoding="utf-8"))
        if path.stem != "update-" + run["mode"]:
            fail("Invoice mode differs from filename", path)

    requests = {}
    for name, mode in POLICIES.items():
        path = EXAMPLES / f"{name}.json"
        run = json.loads(path.read_text(encoding="utf-8"))
        if run["mode"] != mode:
            fail("Routing policy differs from filename", path)
        requests[name] = [row["request"] for row in run["rows"]]
        counts = Counter()
        for row in run["rows"]:
            for server, visits in zip("AB", row["visits"]):
                counts[server] += visits
                expected = f"{server} synthetic response #{counts[server]}"
                if visits and row["reply"] != expected:
                    fail("Fixture reply disagrees with visits", path, row["label"])
    if requests["subject"] != requests["math"]:
        fail("Chapter 2 subject and math runs used different requests")


def check_routing(markdown, page, fail):
    rendered = [code.get_text().strip() for code in page.select("pre code")]
    for item in EXAMPLES.iterdir():
        if item.is_file() and item.read_bytes() != (Path("docs") / item).read_bytes():
            fail("Different copy of the Chapter 2 evidence", item)

    updates = sorted(EXAMPLES.glob("update-*.json"))
    check_examples(updates, fail)
    # Only invoke known offline commands, never snippets from the book.
    commands = [
        ("inspect_routing.py", verb)
        for verb in ("invoices", "similarity", "tutors", "trace")
    ]
    commands.append(("invoice_update.py", "read", *updates))
    commands.append(("tutor_check.py", "read", EXAMPLES / "tutors.json"))
    commands.extend(
        ("route_questions.py", "read", EXAMPLES / f"{name}.json") for name in POLICIES
    )
    parser = MarkdownIt("commonmark", {"html": False})
    fences = [
        token.content for token in parser.parse(markdown) if token.type == "fence"
    ]
    for script, *args in commands:
        result = subprocess.run(
            [sys.executable, "-B", f"tools/{script}", *args],
            text=True,
            capture_output=True,
            check=False,
        )
        if result.returncode or not result.stdout:
            fail(
                "Chapter 2 offline reader failed", script, *args, result.stderr.strip()
            )
        # Several transcripts can share a fence. Preserve spaces and newlines.
        elif not any("\n" + result.stdout in "\n" + fence for fence in fences):
            fail("Missing or altered code block in chapters/02.md", script, *args)
        elif result.stdout.strip() not in rendered:
            fail("Missing Chapter 2 transcript on the rendered page", script, *args)
