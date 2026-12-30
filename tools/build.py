"""Build a publication of ordinary HTML documents with project-relative links."""

import html
import json
import os
import posixpath
import re
import shutil
import subprocess
import zipfile
from hashlib import sha256
from math import ceil
from pathlib import Path
from urllib.parse import unquote, urlsplit
from xml.etree import ElementTree

from bs4 import BeautifulSoup as Soup
from illustrate import front, timing
from markdown_it import MarkdownIt
from capstone_figures import draw_capstone_figures
from distributed_figures import draw_distributed_figures
from draft_figures import draw_draft_figures
from engine_figures import draw_engine_figures
from kv_figures import draw_kv_figures
from opening_figures import draw_opening_figures
from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import get_lexer_by_name
from pygments.util import ClassNotFound
from reader_code import BUNDLE, SourceLibrary, full_page
from routing_figures import draw_routing_figures
from sglang_figures import draw_sglang_figures
from token_figures import draw_token_figures
from trials import draw

os.chdir(Path(__file__).resolve().parents[1])
out = Path("docs")
repo = "https://github.com/sharanharsoor/inside-inference"
domain = "https://sharanharsoor.github.io/inside-inference/"
workbook = Path("lab/inference-learning-workbook")
labs = sorted(workbook.glob("phase-*.md"))
chapters = sorted(Path("chapters").glob("*.md"))
order = "atlas ports pools decisions heads kernels engine benchmarks tenfold disaggregation reading".split()
notes = sorted(
    Path("notes").glob("*.md"),
    key=lambda p: order.index(p.stem) if p.stem in order else len(order),
)
assert len(chapters) == len(labs) == 10
names = [
    "First principles",
    "Semantic Router",
    "Model selection",
    "Tokens & attention",
    "vLLM",
    "KV cache",
    "SGLang",
    "Speculative decoding",
    "llm-d",
    "Integration",
]
slugs = "the-request semantic-router model-selection attention vllm kv-cache sglang speculative-decoding llm-d integration".split()
intros = [
    "Find the process behind an open port and follow a health check.",
    "Separate stored history, cached answers and fresh generation.",
    "Watch a single word send a question to the wrong model.",
    "Build a decoder and account for every position in attention.",
    "Read the scheduler trace where two requests share a step.",
    "Count the bytes in a block and measure the wait a warm prefix saves.",
    "Follow two prompts through a radix tree under memory pressure.",
    "See when guessing ahead saves time and when it costs more.",
    "Send the same prompt to two replicas and follow the routing decision.",
    "Trace a failed response and test an upstream fix against the same input.",
]
shorts = [
    "Find the listening process",
    "Operate the router",
    "Compare routing decisions",
    "Build a decoder",
    "Serve concurrent requests",
    "Measure reuse and eviction",
    "Trace a radix cache",
    "Test speculative decoding",
    "Route across replicas",
    "Trace an integration failure",
]
# Keep section links from the first published edition usable in the expanded text.
old_anchors = {
    chapters[8]: {
        "two-copies-of-the-same-tutor": "one-model-two-memories",
        "would-you-wait-for-a-warm-copy": "how-long-would-you-wait-for-a-hit",
    },
    chapters[9]: {
        "the-second-time-envoy-asks-for-help": "start-with-the-trip-home",
        "change-the-smallest-thing-you-can-see": "can-one-null-change-the-outcome",
        "who-answered-blue": "make-two-servers-say-the-same-thing",
        "both-models-are-up-nobody-answers": "remove-the-component-in-the-middle",
        "turn-an-incident-into-a-question-a-maintainer-can-answer": (
            "how-a-useful-bug-report-gets-smaller"
        ),
    },
}
navnotes = {
    0: ["atlas", "ports"],
    1: ["ports", "pools"],
    2: ["pools", "decisions"],
    3: ["heads", "kernels"],
    4: ["engine", "benchmarks", "atlas"],
    5: ["tenfold", "heads", "disaggregation"],
    6: ["benchmarks", "disaggregation", "atlas", "reading"],
    7: ["kernels", "heads", "disaggregation", "reading"],
    8: ["disaggregation", "benchmarks", "atlas"],
    9: ["pools", "reading", "atlas"],
}
e = lambda s: html.escape(str(s), quote=True)
if out.exists():
    shutil.rmtree(out)
out.mkdir()
(out / ".nojekyll").touch()
(out / "figures").mkdir()
shutil.copytree("theme", out / "theme")
Path("art/front.svg").write_text(front())
Path("art/prefix.svg").write_text(timing())
Path("art/individual-trials.svg").write_text(draw())
draw_opening_figures(Path("art"))
draw_routing_figures(Path("art"))
draw_token_figures(Path("art"))
draw_engine_figures(Path("art"))
draw_kv_figures(Path("art"))
draw_sglang_figures(Path("art"))
draw_draft_figures(Path("art"))
draw_distributed_figures(Path("art"))
draw_capstone_figures(Path("art"))
shutil.copytree("art", out / "art")
shutil.copytree("lab", out / "lab")
shutil.copytree("examples", out / "examples")
sources = SourceLibrary(out)
fonts = out / "theme/fonts"
fonts.mkdir()
for lib, fn in [
    ("variable/newsreader", "newsreader-latin-standard-"),
    ("variable/dm-sans", "dm-sans-latin-wght-"),
    ("ibm-plex-mono", "ibm-plex-mono-latin-400-"),
]:
    pkg = Path(
        "node_modules/@fontsource" + ("-" if lib.startswith("variable") else "/") + lib
    )
    shutil.copy(pkg / "LICENSE", fonts / (pkg.name + "-LICENSE.txt"))
    for style in ["normal", "italic"] if "newsreader" in lib else ["normal"]:
        shutil.copy(
            pkg / "files" / (fn + style + ".woff2"),
            fonts / (pkg.name + "-" + style + ".woff2"),
        )
# Keep the original lab archive byte for byte, independently of page styling.
with zipfile.ZipFile(out / "inference-lab.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for f in sorted(Path("lab").rglob("*")):
        if f.is_file():
            entry = zipfile.ZipInfo(
                f.relative_to("lab").as_posix(), (2026, 12, 29, 0, 0, 0)
            )
            entry.compress_type = zipfile.ZIP_DEFLATED
            entry.external_attr = 0o100644 << 16
            z.writestr(entry, f.read_bytes())


def path(p):
    p = Path(p)
    if p in chapters:
        return f"chapters/{slugs[chapters.index(p)]}.html"
    if p in labs:
        return f"labs/{slugs[labs.index(p)]}.html"
    if p == workbook / "EXPERIMENTS.md":
        return "labs/experiments.html"
    if p.suffix == ".md":
        return p.with_suffix(".html").as_posix()
    return p.as_posix()


def meta(p):
    raw = p.read_text().strip()
    title = re.sub(r"^#+\s*", "", raw.splitlines()[0]).replace("`", "")
    if p in labs:
        title = shorts[labs.index(p)]
    if p == workbook / "EXPERIMENTS.md":
        title = "The experiment index"
    if p == workbook / "README.md":
        title = "Using the workbook"
    if p == Path("lab/README.md"):
        title = "Verify the archive"
    mins = ceil(len(re.sub(r"(?ms)^```.*?^```|^~~~.*?^~~~", "", raw).split()) / 205)
    return title, max(1, mins)


pages = chapters + notes + sorted(Path("lab").rglob("*.md")) + [Path("about.md")]
info = {p: meta(p) for p in pages}
# Keep earlier figure URLs usable for readers who saved the original sketches.
diagrams = {}
for sketch in sorted(Path("art/sketches").glob("*.mmd")):
    source = sketch.read_text().rstrip("\n")
    name = sha256(source.encode()).hexdigest()[:14] + ".svg"
    diagrams[str(out / "figures" / name)] = source
index = []
md = MarkdownIt("commonmark", {"html": False}).enable(["table", "strikethrough"])
hl = HtmlFormatter(nowrap=True, style="friendly")
(out / "theme/code.css").write_text(hl.get_style_defs(".snippet"))


def fence(self, tokens, idx, options, env):
    tok = tokens[idx]
    lang = tok.info.strip().split(" ")[0]
    code = tok.content.rstrip("\n")
    if lang == "mermaid":
        target = "figures/" + sha256(code.encode()).hexdigest()[:14] + ".svg"
        diagrams[str(out / target)] = code
        url = rel(target)
        return f'<figure><a href="{url}"><img src="{url}" alt="Diagram" loading="lazy"></a><figcaption><a href="{url}">Open full size ↗</a><details><summary>Diagram source</summary><pre>{e(code)}</pre></details></figcaption></figure>'
    try:
        body = highlight(code, get_lexer_by_name(lang), hl)
    except ClassNotFound:
        body = e(code)
    return f'<div class="snippet"><div><span>{e(lang or "text")}</span><button type="button" data-copy hidden>Copy</button></div><pre tabindex="0"><code>{body}</code></pre></div>\n'


md.add_render_rule("fence", fence)


def rel(dest):
    n, _, frag = str(dest).partition("#")
    return posixpath.relpath(n or here, posixpath.dirname(here)) + (
        "#" + frag if frag else ""
    )


def ref(p, label=None):
    return f'<a href="{rel(path(p))}">{e(label or info[p][0])}</a>'


def slug(s):
    return re.sub(r"[^\w -]", "", s.lower()).strip().replace(" ", "-")


def process(p):
    raw = p.read_text().strip()
    src = raw.partition("\n")[2] if raw.startswith("#") else raw
    soup = Soup(md.render(src), "html.parser")
    for a in soup.select("a[href],img[src]"):
        key = "src" if a.name == "img" else "href"
        link = a[key]
        u = urlsplit(link)
        if u.path.startswith("../docs/figures/") and not (u.scheme or u.netloc):
            a[key] = rel(u.path.removeprefix("../docs/"))
            continue
        if u.scheme or not u.path or u.netloc or "figures/" in link:
            continue
        dest = Path(os.path.normpath(p.parent / unquote(u.path)))
        if dest in (Path("docs") / BUNDLE, Path("docs/inference-lab.zip")):
            a[key] = rel(dest.name)
            continue
        if (
            key == "href"
            and not u.fragment
            and dest.is_file()
            and dest.suffix
            in (
                ".py",
                ".go",
                ".sh",
                ".zsh",
                ".yaml",
                ".toml",
                ".jsonl",
                ".json",
                ".patch",
                ".js",
            )
        ):
            sources.seen[str(dest)][here] = info[p][0]
            a[key] = rel(full_page(str(dest)))
            continue
        if dest.is_dir() and (dest / "README.md").is_file():
            dest = dest / "README.md"
        if dest.is_dir():
            a[key] = repo + "/tree/main/" + str(dest)
        elif dest.suffix in (".py", ".go", ".sh", ".zsh", ".patch", ".js"):
            a[key] = (
                repo
                + "/blob/main/"
                + str(dest)
                + ("#" + u.fragment if u.fragment else "")
            )
        else:
            a[key] = rel(path(dest) + ("#" + u.fragment if u.fragment else ""))
    fences = [t for t in md.parse(src) if t.type == "fence"]
    if p in chapters:
        sources.attach(soup, fences, chapters.index(p), here, rel)
    else:
        sources.supplementary(soup, fences, here, rel)
    toc = []
    used = set()
    current = info[p][0]
    for el in soup.select("h2,h3,h4,img,table"):
        if el.name == "table":
            el.wrap(soup.new_tag("div", attrs={"class": "table", "tabindex": "0"}))
        elif el.name == "img":
            el["loading"] = "lazy"
            # Reserve the space before a lazy-loaded plate comes into view.
            if p in chapters and el["src"].endswith(".svg"):
                image_path = (out / Path(here).parent / unquote(el["src"])).resolve()
                plate = ElementTree.parse(image_path).getroot()
                for dimension, value in zip(
                    ("width", "height"), plate.attrib["viewBox"].split()[2:]
                ):
                    el[dimension] = plate.attrib.get(dimension, value)
            if el["alt"] == "Diagram":
                el["alt"] = current + ". The text version is under Diagram source."
            if el.parent.name == "p":
                box = soup.new_tag("figure")
                if len(el.parent.contents) == 1:
                    el.parent.replace_with(box)
                else:
                    el.replace_with(box)
                a = soup.new_tag("a", href=el["src"])
                a.append(el)
                box.append(a)
                cap = soup.new_tag("figcaption")
                cap.string = el["alt"]
                box.append(cap)
        else:
            current = el.get_text(" ", strip=True)
            base = slug(el.get_text()) or "section"
            k = base
            n = 1
            while k in used:
                k = base + "-" + str(n)
                n += 1
            used.add(k)
            el["id"] = k
            previous = old_anchors.get(p, {}).get(k)
            if previous:
                el.insert(0, soup.new_tag("span", id=previous))
            if el.name == "h2":
                toc.append((k, current))
            anchor = soup.new_tag(
                "a",
                attrs={
                    "class": "anchor",
                    "aria-label": "Link to " + current,
                    "href": "#" + k,
                },
            )
            anchor.string = "#"
            el.append(anchor)
    intro = ""
    if p in chapters + notes and soup.find("p"):
        intro = str(soup.find("p").extract())
    envintro = Soup(intro, "html.parser").get_text(" ", strip=True)
    for j, h in enumerate([None] + soup.select("h2,h3")):
        block = []
        for item in h.next_siblings if h else soup.contents:
            if item.name in ["h2", "h3"]:
                break
            if item.name in ["p", "ul", "ol", "blockquote", "table"] or (
                item.name == "div" and "table" in item.get("class", [])
            ):
                block.append(item.get_text(" ", strip=True))
        key = h["id"] if h else ""
        index.append(
            [
                here + ("#" + key if key else ""),
                info[p][0],
                h.get_text().rstrip("#") if h else "",
                ((envintro + " " if not key else "") + " ".join(block))[:3500],
                section(p),
            ]
        )
    return str(soup), intro, toc


def section(p):
    if p in chapters:
        return names[chapters.index(p)]
    if p in notes:
        return "Field note"
    return "Lab" if p.parts[0] == "lab" else "About"


arrow = '<span class="arrow" aria-hidden="true">→</span>'
github = '<svg viewBox="0 0 24 24" width="21" height="21" aria-hidden="true" fill="currentColor"><path d="M12 .8a11.45 11.45 0 0 0-3.62 22.31c.57.1.78-.25.78-.55v-2.12c-3.19.69-3.86-1.34-3.86-1.34-.52-1.32-1.27-1.67-1.27-1.67-1.04-.71.08-.7.08-.7 1.15.08 1.75 1.18 1.75 1.18 1.02 1.75 2.68 1.24 3.33.95.1-.74.4-1.25.73-1.54-2.54-.28-5.22-1.27-5.22-5.66 0-1.25.45-2.27 1.18-3.07-.12-.29-.51-1.45.11-3.03 0 0 .96-.31 3.15 1.17a11.2 11.2 0 0 1 5.73 0c2.18-1.48 3.14-1.17 3.14-1.17.63 1.58.24 2.74.12 3.03.73.8 1.18 1.82 1.18 3.07 0 4.4-2.68 5.37-5.23 5.65.41.35.78 1.06.78 2.14v3.11c0 .3.2.66.79.55A11.45 11.45 0 0 0 12 .8Z"/></svg>'
glass = '<svg viewBox="0 0 24 24" width="21" height="21" fill="none" stroke="currentColor" stroke-width="1.8" aria-hidden="true"><circle cx="10.4" cy="10.4" r="7"/><path d="m15.8 15.8 5 5"/></svg>'


def write(title, desc, body, kind=""):
    root = rel("index.html")[:-10] or "./"
    full = e(
        title + " · Inside Inference"
        if title
        else "Inside Inference · A field guide to LLM serving"
    )

    def nav(label, url):
        active = 'aria-current="page"' if kind == label else ""
        return f'<a {active} href="{rel(url)}">{label}</a>'

    brand = f'<a class="brand" href="{rel("index.html")}"><img width="32" height="32" alt="" src="{root}theme/mark.svg">Inside Inference</a>'
    page = f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{full}</title><meta name="description" content="{e(desc)}"><meta name="author" content="Sharan Harsoor">
<link rel="canonical" href="{domain + here}"><meta property="og:title" content="{full}"><meta property="og:type" content="article"><meta property="og:description" content="{e(desc)}">
<link rel="icon" href="{root}theme/mark.svg"><link rel="preload" href="{root}theme/fonts/newsreader-normal.woff2" as="font" type="font/woff2" crossorigin>
<link rel="stylesheet" href="{root}theme/reader.css"><link rel="stylesheet" href="{root}theme/code.css">
<script defer src="{root}theme/read.js"></script></head><body data-root="{root}">
<a href="#main" class="skip">Skip to content</a>
<header class="mast wide">{brand}<nav aria-label="Main">{nav("Chapters", "index.html#chapters")}{nav("Field notes", "field-notes.html")}{nav("Labs", "laboratory.html")}{nav("About", "about.html")}</nav>
<div class="actions"><button data-search title="Search (⌘ K or Ctrl K)" aria-label="Search articles and labs" hidden>{glass}</button><a href="{repo}" aria-label="GitHub repository" title="GitHub">{github}</a></div></header>
<main id="main">{body}</main>
<footer class="wide">{brand}<span>Written by <a href="https://github.com/sharanharsoor">Sharan Harsoor</a></span><a href="{repo}/blob/main/CONTRIBUTING.md">Contribute ↗</a><a href="#main">Back to top ↑</a></footer>
<dialog aria-label="Search"><form method="dialog">{glass}<input type="search" placeholder="Search chapters, notes and labs" aria-label="Search chapters, notes and labs" autocomplete="off"><button aria-label="Close search">Esc</button></form><div id="matches" aria-live="polite"></div></dialog>
</body></html>'''
    f = out / here
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(page)


def contents(collection):
    rows = ""
    for i, p in enumerate(collection):
        num = f"{i:02}" if collection != notes else "✳"
        title, mins = info[p]
        subtitle = names[i] if collection != notes else ""
        if collection == labs:
            subtitle = intros[i]
        if collection == notes:
            subtitle = {
                "atlas": "Figures",
                "ports": "Infrastructure",
                "engine": "Source walk",
                "pools": "Policy and protocols",
                "heads": "Attention",
                "disaggregation": "KV transfer",
                "tenfold": "Memory claims",
                "kernels": "Attention kernels",
                "decisions": "Decision models",
                "benchmarks": "Performance",
                "reading": "Reading list",
            }.get(p.stem, "Research")
        rows += f'''<li><a href="{rel(path(p))}"><span class="num">{num}</span><span class="entry"><span class="topic">{e(subtitle)}</span><span class="entryname">{e(title)}</span></span><span class="mins">{mins} min</span>{arrow}</a></li>'''
    return '<ol class="rows">' + rows + "</ol>"


def article(p):
    global here
    here = path(p)
    title, mins = info[p]
    body, lede, toc = process(p)
    kind = (
        "Chapters"
        if p in chapters
        else "Field notes"
        if p in notes
        else "Labs"
        if p.parts[0] == "lab"
        else "About"
    )
    label = kind
    idx = chapters.index(p) if p in chapters else labs.index(p) if p in labs else None
    if idx is not None:
        label = (
            ("Chapter" if p in chapters else "Lab")
            + f" {idx:02} &nbsp; / &nbsp; "
            + e(names[idx])
        )
    elif p in notes:
        label = "Field note"
    elif p.parts[0] == "lab":
        label = "Lab notebook"
    series = (
        chapters
        if p in chapters
        else labs
        if p in labs
        else notes
        if p in notes
        else []
    )
    sectionlinks = "".join(f'<a href="#{s}">{e(t)}</a>' for s, t in toc)
    onpage = (
        f'<details class="toc"><summary>In this article</summary>{sectionlinks}</details>'
        if len(toc) > 1
        else ""
    )
    trail = ""
    if series:
        i = series.index(p)
        for j, word in [(i - 1, "← Previous"), (i + 1, "Next →")]:
            if j in range(len(series)):
                dst = series[j]
                trail += f'<a href="{rel(path(dst))}"><small>{word}</small>{e(info[dst][0])}</a>'
            else:
                trail += "<span></span>"
    comp = ""
    seealso = []
    if idx is not None:
        other = labs[idx] if p in chapters else chapters[idx]
        comp = " · " + ref(
            other, "Run the lab" if p in chapters else "Read the chapter"
        )
        if p in chapters[2:]:
            comp = ' · <a href="#run-the-experiments-yourself">Run the lab</a>'
        comp += f' · <a href="{rel(BUNDLE)}" download>Code &amp; data (ZIP)</a>'
        seealso = (
            [other]
            + [i for i in pages if f"/assets/phase-{idx:02}/" in i.as_posix()]
            + [n for n in notes if n.stem in navnotes.get(idx, [])]
        )
    if p in notes:
        seealso = [chapters[i] for i, nn in navnotes.items() if p.stem in nn]
    if p in chapters + notes:
        seealso += [
            i for i in notes if i.stem == "reading" and i != p and i not in seealso
        ]
    end = (
        '<section class="related"><h2>Keep exploring</h2>'
        + "".join(f"<p>{ref(i)} {arrow}</p>" for i in seealso)
        + "</section>"
        if seealso
        else ""
    )
    blurb = Soup(lede or body, "html.parser").get_text(" ", strip=True)[:200]
    write(
        title,
        blurb,
        f'''<article class="reading">
    <header class="intro"><div class="eyebrow">{label}</div><h1>{e(title)}</h1><div class="lede">{lede}</div>
    <div class="by">Sharan Harsoor &nbsp; · &nbsp; {mins} min read{comp}</div>{onpage}</header>
    <div class="prose">{body}</div>{end}
    <div class="feedback"><a href="{repo}/blob/main/{p}">Read the Markdown ↗</a><a href="{repo}/edit/main/{p}">Suggest an edit ↗</a></div>
    <nav class="pagepair" aria-label="Continue reading">{trail}</nav></article>''',
        kind,
    )


for page in pages:
    article(page)
sources.save()
for here in [*sources.entries, *(full_page(file) for file in sources.seen)]:
    title, body = sources.pages(here, rel, path, info, repo)
    write(title, f"{title} · Code and data from Inside Inference", body)
here = "index.html"
write(
    "",
    "A field guide to LLM inference, from the first request to a fleet of models. Ten illustrated chapters with code, source links and reproducible experiments.",
    f"""
<section class="front wide"><div><div class="eyebrow"><i></i>A field guide to LLM serving</div>
<h1>How an LLM<br><em>answers you.</em></h1>
<p>Follow one request from the first HTTP call to the last token. Read the code, trace the decisions and try the experiments yourself.</p>
<div class="signature">By <a href="about.html">Sharan Harsoor</a></div>
</div><img src="art/front.svg" width="544" height="410" fetchpriority="high" alt="A cutaway drawing of a token sequence, cache blocks and a field of scores."></section>
<section class="catalog wide" id="chapters"><h2>Chapters</h2>{contents(chapters)}</section>
<section class="catalog wide"><h2><a href="field-notes.html">Field notes {arrow}</a></h2>{contents(notes)}</section>
""",
)
here = "field-notes.html"
write(
    "Field notes",
    "Focused investigations into research and production techniques.",
    f"""<div class="wide collection"><h1>Field notes</h1><p>These essays connect published research to the code that serves a request. Explore the <a href="notes/atlas.html">visual index</a> or follow the <a href="notes/reading.html">annotated reading list</a> into the source.</p>{contents(notes)}</div>""",
    "Field notes",
)
here = "laboratory.html"
write(
    "Labs",
    "Reproducible LLM inference experiments with scripts, diagrams and measured traces.",
    f"""<div class="wide collection"><h1>Lab notebook</h1><p>Read the commands alongside the observations. Each lab keeps its original phase number so you can find the corresponding scripts, diagrams and raw measurements.</p>
<div class="jump">{ref(workbook / "EXPERIMENTS.md")}<a href="inference-lab.zip" download>Original lab archive ↓</a><a href="inside-inference-code.zip" download>All code and data ↓</a>{ref("lab/README.md", "Verify your copy")}<a href="notes/atlas.html">Visual index</a></div>
{contents(labs)}</div>""",
    "Labs",
)
(out / "search.json").write_text(
    json.dumps(index, ensure_ascii=False, separators=(",", ":"))
)
# Local file URLs cannot fetch JSON in most browsers. Ship the same data as a
# lazy, local script for readers opening the unzipped site from disk.
(out / "search-file.js").write_text(
    "window.insideInferenceIndex = " + (out / "search.json").read_text() + "\n"
)
(out / "sitemap.xml").write_text(
    '<?xml version="1.0" encoding="UTF-8"?><urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">'
    + "".join(
        "<url><loc>" + domain + page + "</loc></url>"
        for page in ["index.html", "field-notes.html", "laboratory.html"]
        + [path(p) for p in pages]
    )
    + "</urlset>"
)
(out / "404.html").write_text(
    f'<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Page unavailable | Inside Inference</title><link rel="stylesheet" href="{domain}theme/reader.css"><main class="wide collection"><h1>Page unavailable</h1><p><a href="{domain}">Back to Inside Inference →</a></p></main></html>'
)
subprocess.run(
    ["node", "tools/diagrams.mjs"], input=json.dumps(diagrams), text=True, check=True
)
print(
    f"Built {len(chapters)} chapters, {len(notes)} field notes, {len(pages) - len(chapters) - len(notes) - 1} lab pages, {len(diagrams)} distinct flow diagrams and {len(index)} search entries."
)
