"""Trace examples from Markdown through the reading page to code and downloads."""

import subprocess
import sys
from pathlib import Path
from urllib.parse import unquote, urlsplit

from markdown_it import MarkdownIt
from reader_code import MAP, TITLES, example_id

MARKDOWN = MarkdownIt("commonmark", {"html": False}).enable(["table", "strikethrough"])
TOKEN_VIEWS = ("pieces", "first", "steps", "heads", "timing", "edges", "sampling")
READERS = {
    9: [
        ("inspect_capstone.py", name)
        for name in (
            "three",
            "boundary",
            "switch",
            "route",
            "counters",
            "joins",
            "repeat",
            "fault",
            "codec",
            "fields",
            "fixtures",
            "usage",
            "endings",
            "totals",
            "contract",
        )
    ],
    8: [
        ("inspect_distributed.py", name)
        for name in (
            "placement",
            "eviction",
            "prefix",
            "join",
            "queue",
            "members",
            "scores",
            "third",
            "weights",
            "discovery",
            "rollout",
            "scale",
            "clients",
            "missing",
            "evidence",
        )
    ],
    7: [
        *(
            ("inspect_draft.py", name)
            for name in (
                "answers",
                "copy",
                "comma",
                "crop",
                "work",
                "pairs",
                "costs",
                "sampling",
                "weight",
                "rounding",
                "storage",
                "tiles",
                "shards",
                "experts",
            )
        ),
        ("draft_repair.py", "read"),
        ("draft_horizon.py",),
    ],
    6: [
        *(
            ("inspect_sglang.py", name)
            for name in (
                "radix",
                "requests",
                "pressure",
                "capacity",
                "prefix",
                "attention",
                "comparison",
                "streams",
                "schema",
                "batches",
            )
        ),
        ("sglang_cuts.py", "read", "examples/sglang/cuts.json"),
        ("sglang_cuts.py", "fork", "examples/sglang/cuts.json"),
    ],
    5: [
        *(
            ("inspect_kv.py", name)
            for name in (
                "geometry",
                "toy",
                "shelf",
                "prefix",
                "pressure",
                "preempt",
                "transfer",
                "cost",
                "repeat",
            )
        ),
        ("kv_boundary.py", "read", "examples/kv/boundaries.json"),
        ("kv_inventory.py", "read", "examples/kv/replication.json"),
        ("kv_pauses.py", "read", "examples/kv/pauses.json"),
    ],
    4: [
        *(
            ("inspect_engine.py", name)
            for name in (
                "batching",
                "offline",
                "served",
                "concurrency",
                "waits",
                "chunks",
                "cancel",
            )
        ),
        ("slot_probe.py", "read", "examples/engine"),
        ("prompt_positions.py", "read", "examples/engine/positions.json"),
    ],
    0: [("first_requests.py", "outage")],
    1: [("first_requests.py", name) for name in ("chat", "ports", "memory", "restart", "staging")],
    3: [
        *(("inspect_tokens.py", name) for name in TOKEN_VIEWS),
        ("attention_probe.py", "read", "examples/tokens/attention.json"),
        ("prefix_probe.py", "read", "examples/tokens/invoices.json"),
    ],
}


def local_path(origin, anchor):
    if anchor is None:
        return None
    link = urlsplit(anchor.get("href", ""))
    if not link.path or link.scheme or link.netloc:
        return None
    return (origin.parent / unquote(link.path)).resolve()


def check_code_page(root, page, soup, fail):
    """Read exactly what the Copy handler takes from the snippet."""
    name = page.relative_to(root)
    panels = soup.select("div.snippet")
    if len(panels) != 1:
        fail("Expected one code panel", name)
        return ""
    panel = panels[0]
    code = panel.select_one("code")
    if (
        code is None
        or code.parent.name != "pre"
        or not panel.select_one("button[data-copy]")
    ):
        fail("Missing code or copy button", name)
        return ""
    text = code.get_text()
    download = panel.select_one("a[download][href]")
    target = local_path(page, download)
    if not target or not target.is_relative_to(root) or not target.is_file():
        fail("Missing local code download", name)
        return text
    if not download["download"]:
        fail("Missing download filename", name)
    content = target.read_bytes()
    if text.encode("utf-8") != content:
        fail("Copy and download differ", name)
    if name.parts[1] == "files":
        original = Path(*name.parts[2:]).with_suffix("")
        if not original.is_file() or original.read_bytes() != content:
            fail("Download differs from repository file", name, original)
    return text


def chapter_examples(page, soup, chapter, code_pages, fail):
    """Restore the original reading order, including commands behind links."""
    source = Path(f"chapters/{chapter:02}.md").read_text(encoding="utf-8")
    fences = (token for token in MARKDOWN.parse(source) if token.type == "fence")
    examples = {
        i: token.content
        for i, token in enumerate(fences, 1)
        if token.info.strip() != "mermaid"
    }
    entries = MAP[chapter]
    titles = TITLES[chapter]
    outputs = {i for i, row in entries.items() if row[0].endswith("output")}
    if set(entries) != set(examples) or set(titles) != set(examples) - outputs:
        fail("Chapter example metadata differs from fences", page.name)
    blocks = soup.select(".prose a.view-code, .prose div.snippet")
    if [b.get("id") for b in blocks] != [f"example-{example_id(chapter, i)}" for i in examples]:
        fail("Missing or reordered chapter examples", page.name)
    if len(soup.select(".prose pre code")) != len(outputs):
        fail("Unexpected inline code block count", page.name)

    commands = {local_path(page, block) for block in blocks if block.name == "a"}
    rendered = []
    for (i, expected), block in zip(examples.items(), blocks):
        if i in outputs:
            code = block.select_one("pre code")
            anchor = block.select_one("a[href]")
            target = local_path(page, anchor)
            if (
                target not in commands
                or target not in code_pages
                or anchor.get_text(strip=True) != "Source"
            ):
                fail("Missing local output source", page.name, i)
            text = code.get_text() if code else ""
        else:
            target = local_path(page, block)
            title = block.select_one("span")
            if target not in code_pages or "View code" not in block.get_text():
                fail("Missing local code link", page.name, i)
            if title is None or title.get_text(strip=True) != titles.get(i):
                fail("Missing or different code link title", page.name, i)
            text = code_pages.get(target, "")
        if text != expected:
            fail("Published example differs from Markdown", page.name, i)
        rendered.append(text.rstrip("\n"))
    return rendered


def check_transcripts(chapter, snippets, fail):
    """Run only these known offline readers. Never execute chapter text."""
    for reader, *args in READERS.get(chapter, []):
        command = [f"tools/{reader}", *args]
        invocation = "python3 -B " + " ".join(command)
        if invocation not in snippets:
            fail("Missing offline command", chapter, invocation)
            continue
        result = subprocess.run(
            [sys.executable, "-B", *command],
            text=True,
            capture_output=True,
            check=False,
        )
        # Discussion separates the three parts of the memory transcript.
        start = snippets.index(invocation) + 1
        count = 3 if args == ["memory"] else 1
        if result.returncode or not result.stdout:
            fail("Offline reader failed", chapter, invocation, result.stderr.strip())
        elif result.stdout.rstrip("\n") != "\n\n".join(snippets[start : start + count]):
            fail("Offline transcript differs", chapter, invocation)
