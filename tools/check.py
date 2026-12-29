"""Check the rendered reader, including its project-relative path and local ZIP."""

from pathlib import Path
import hashlib, os, json, subprocess, sys, zipfile
from urllib.parse import unquote, urlsplit
import xml.etree.ElementTree as xml
from bs4 import BeautifulSoup
from check_routing import check_routing

os.chdir(Path(__file__).resolve().parents[1])
root = Path("docs").resolve()
errors = []
ids = {}
references = []


def fail(*args):
    errors.append(" ".join(str(x) for x in args))


def check_target(origin, href):
    link = urlsplit(href)
    if link.scheme or link.netloc:
        if link.scheme not in ("http", "https", "mailto"):
            fail("Unexpected scheme", origin, href)
        prefix = "https://github.com/sharanharsoor/inside-inference/blob/main/"
        if (
            href.startswith(prefix)
            and not Path(unquote(href[len(prefix) :].split("#")[0])).is_file()
        ):
            fail("Missing repository file", origin.relative_to(root), href)
        return
    dest = (origin.parent / unquote(link.path)).resolve() if link.path else origin
    if dest.is_dir():
        dest /= "index.html"
    if not dest.is_relative_to(root) or not dest.is_file():
        fail("Missing path", origin.relative_to(root), href)
    if link.fragment and dest in ids and unquote(link.fragment) not in ids[dest]:
        fail("Missing anchor", origin.relative_to(root), href)


for p in sorted(root.rglob("*.html")):
    soup = BeautifulSoup(p.read_text(), "html.parser")
    ids[p] = {el["id"] for el in soup.select("[id]")}
    if len(ids[p]) != len(soup.select("[id]")):
        fail("Duplicate ID", p.relative_to(root))
    if soup.select("body[data-root]"):
        if len(soup.select("h1")) != 1:
            fail("Heading count", p.relative_to(root))
        if not soup.select_one("title") or not soup.select_one("main"):
            fail("No title or main", p.relative_to(root))
        if soup.select("img:not([alt])"):
            fail("Missing image description", p.relative_to(root))
        if soup.select("img[src^=http],script[src^=http]"):
            fail("Third-party resource", p.relative_to(root))
    for el in soup.select("[href],[src]"):
        references.append((p, el.get("href") or el.get("src") or ""))
if (root / "search-file.js").read_text().strip() != "window.insideInferenceIndex = " + (
    root / "search.json"
).read_text():
    fail("Offline search data differs from web index")
subprocess.run(["node", "--check", str(root / "search-file.js")], check=True)
for row in json.loads((root / "search.json").read_text()):
    references.append((root / "index.html", row[0]))
for origin, url in references:
    check_target(origin, url)
for p in [*root.rglob("*.svg"), root / "sitemap.xml"]:
    try:
        xml.parse(p)
    except Exception as err:
        fail("Invalid XML", p.relative_to(root), err)
with zipfile.ZipFile(root / "inference-lab.zip") as z:
    expected = [
        f.relative_to("lab").as_posix() for f in Path("lab").rglob("*") if f.is_file()
    ]
    if sorted(z.namelist()) != sorted(expected):
        fail("Lab ZIP file list")
    for name in expected:
        if z.read(name) != (Path("lab") / name).read_bytes():
            fail("ZIP mismatch", name)
    for line in z.read("SHA256SUMS").decode().splitlines():
        digest, name = line.split("  ", 1)
        if hashlib.sha256(z.read(name)).hexdigest() != digest:
            fail("Checksum mismatch", name)
# Check that readers of the opening chapters can reproduce the printed
# transcripts from the archived data, without a live account or daemon.
for chapter, commands in [
    ("the-request", ["outage"]),
    ("model-selection", []),
    ("semantic-router", ["chat", "ports", "memory", "restart"]),
]:
    page = root / "chapters" / f"{chapter}.html"
    soup = BeautifulSoup(page.read_text(), "html.parser")
    for image in soup.select("figure img"):
        if not (image.get("width") and image.get("height")):
            fail("Missing diagram dimensions", chapter, image.get("src"))
    snippets = [code.get_text().strip() for code in soup.select("pre code")]
    for command in commands:
        invocation = f"python3 -B tools/first_requests.py {command}"
        if invocation not in snippets:
            fail("Missing offline command", chapter, command)
            continue
        answer = subprocess.check_output(
            [sys.executable, "-B", "tools/first_requests.py", command], text=True
        ).strip()
        # The memory example pauses for discussion twice in the middle.
        start = snippets.index(invocation) + 1
        count = 3 if command == "memory" else 1
        if answer != "\n\n".join(snippets[start : start + count]):
            fail("Offline transcript differs", chapter, command)
check_routing(
    Path("chapters/02.md").read_text(encoding="utf-8"),
    BeautifulSoup((root / "chapters/model-selection.html").read_text(), "html.parser"),
    fail,
)
subprocess.run(["node", "--check", "theme/read.js"], check=True)
for err in errors[:30]:
    print(err)
print(
    len(ids),
    "HTML files,",
    len(references),
    "references,",
    len(expected),
    "lab files,",
    len(errors),
    "errors",
)
raise SystemExit(bool(errors))
