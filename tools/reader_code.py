"""Keep source files off the reading page and available without JavaScript."""

from collections import defaultdict
from html import escape
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import example_capstone
import example_distributed
import example_draft
import example_engine
import example_kv
import example_opening
import example_sglang
import example_tokens

MAP = (
    example_opening.MAP
    | example_tokens.MAP
    | example_engine.MAP
    | example_kv.MAP
    | example_sglang.MAP
    | example_draft.MAP
    | example_distributed.MAP
    | example_capstone.MAP
)
TITLES = (
    example_opening.TITLES
    | example_tokens.TITLES
    | example_engine.TITLES
    | example_kv.TITLES
    | example_sglang.TITLES
    | example_draft.TITLES
    | example_distributed.TITLES
    | example_capstone.TITLES
)
BUNDLE = "inside-inference-code.zip"
EXT = {"bash": "sh", "python": "py", "yaml": "yaml", "json": "json", "go": "go"}
HINT = {
    "Offline check": "Read saved measurements from the unpacked book folder. No service needs to be running.",
    "Code excerpt": "This excerpt illustrates one step. Use the full source and lab instructions below to reproduce the experiment.",
    "Configuration": "This is a configuration excerpt. See the related files for the surrounding setup.",
    "Live lab": "This step runs an experiment. Check the chapter prerequisites and run the preparation steps in order.",
    "Live command": "This command needs the setup described in the chapter. Keep the same terminal for commands that share variables.",
    "Setup": "Run the preparation steps in chapter order. Keep the same terminal unless the instructions call for another one.",
    "Cleanup": "Check that these names belong to your lab before stopping any services.",
    "Example input": "This is the input used in the example. See the linked files for how to send it.",
    "Calculation": "Use the inputs from the chapter to check the arithmetic.",
}


# Each pair gives the number of the preceding published example and the
# number of additions. Keep existing bookmarks, including output anchors and
# raw command downloads, when inserting steps into the middle of a chapter.
INSERTIONS = {
    1: ((34, 2),),
    3: ((14, 2),),
    4: ((10, 2), (21, 1)),
    5: ((4, 2),),
    6: ((18, 2),),
    7: ((30, 2),),
    8: ((28, 2),),
    # Keep the stream command and its output between the existing 22b and 22c.
    9: ((22, ("a", "b", "b1", "b2", "c", "d", "e", "f")), (26, 2)),
    "labs/vllm.html": ((2, 1),),
    "labs/llm-d.html": ((24, 1),),
}


def example_id(section, position):
    """Turn the reading position into a stable link, such as 14, 14a or 15."""
    for after, additions in INSERTIONS.get(section, ()):
        if position <= after:
            break
        suffixes = (
            "abcdefghijklmnopqrstuvwxyz"[:additions]
            if isinstance(additions, int)
            else additions
        )
        if position <= after + len(suffixes):
            return f"{after:02}{suffixes[position - after - 1]}"
        position -= len(suffixes)
    return f"{position:02}"


def full_page(name):
    return "code/files/" + name + ".html"


def reader_link(soup, text, url, **attrs):
    link = soup.new_tag("a", href=url, attrs=attrs)
    link.string = text
    return link


class SourceLibrary:
    def __init__(self, out):
        self.out = out
        self.entries = {}
        self.seen = defaultdict(dict)
        self.commands = {}

    def attach(self, soup, fences, chapter, here, rel):
        entries = MAP[chapter]
        titles = TITLES[chapter]
        ids = [k for k, tok in enumerate(fences, 1) if tok.info != "mermaid"]
        snippets = soup.select("div.snippet")
        if set(entries) != set(ids) or len(snippets) != len(ids):
            raise ValueError(f"Unmapped examples in chapter {chapter}")
        primary = [k for k in ids if not entries[k][0].endswith("output")]
        if set(primary) != set(titles):
            raise ValueError(f"Missing titles for chapter {chapter}")

        def url(k):
            return f"code/{chapter:02}/{example_id(chapter, k)}.html"

        for k, box in zip(ids, snippets):
            label, *resources = entries[k]
            ident = f"example-{example_id(chapter, k)}"
            if k not in primary:
                step = max((i for i in primary if i < k), default=primary[0])
                box["id"] = ident
                bar = box.find("div")
                bar.span.string = label
                bar.button.replace_with(
                    reader_link(
                        soup,
                        "Source",
                        rel(url(step)),
                        **{"aria-label": "Source for this result. " + titles[step]},
                    )
                )
                continue
            title = titles[k]
            lang = fences[k - 1].info
            name = f"commands/{chapter:02}/{example_id(chapter, k)}." + EXT.get(lang, "txt")
            self.commands[name] = fences[k - 1].content
            self.entries[url(k)] = (
                chapter,
                k,
                name,
                label,
                title,
                here + "#" + ident,
                resources,
            )
            j = primary.index(k)
            end = primary[j + 1] if j + 1 < len(primary) else len(fences) + 1
            for i in range(1 if j == 0 else k + 1, end):
                if i != k and i in entries:
                    resources.extend(entries[i][1:])
            link = reader_link(
                soup, "View code", rel(url(k)), id=ident, **{"class": "view-code"}
            )
            detail = soup.new_tag("span")
            detail.string = title
            link.append(" ")
            link.append(detail)
            box.replace_with(link)
        for file, (registered, _, _, _, title, _, resources) in self.entries.items():
            if registered != chapter:
                continue
            for resource in resources:
                target = resource.partition("#")[0]
                if not Path(target).is_file():
                    raise FileNotFoundError(resource)
                if not target.endswith(".md"):
                    self.seen[target][file] = title

    def supplementary(self, soup, fences, here, rel):
        """Keep the step-by-step workbook usable without leaving a worksheet."""
        steps = [t for t in fences if t.info != "mermaid"]
        for i, (token, box) in enumerate(
            zip(steps, soup.select("div.snippet"), strict=True), 1
        ):
            if token.info in ("text", "http", "json"):
                continue
            name = f"commands/{here.removesuffix('.html')}/{example_id(here, i)}." + EXT.get(
                token.info, token.info or "txt"
            )
            self.commands[name] = token.content
            box.code.string = token.content
            box.button.insert_before(
                reader_link(
                    soup,
                    "Download",
                    rel(name),
                    download=f"{Path(here).stem}-{Path(name).name}",
                )
            )
            wrap = soup.new_tag("details", attrs={"class": "work-step"})
            box.wrap(wrap)
            title = soup.new_tag("summary")
            title.string = f"View code · {token.info or 'Text'} · {example_id(here, i)}"
            wrap.insert(0, title)

    def save(self):
        for name, text in self.commands.items():
            target = self.out / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text, encoding="utf-8")
        # The intact original archive remains separate. This companion bundle
        # keeps scripts, relative imports, data and the printed commands together.
        files = set()
        for folder in ["lab", "tools", "examples", "chapters", "notes", "art", "theme"]:
            for path in Path(folder).rglob("*"):
                if path.is_file() and not any(
                    part.startswith(".") or part == "__pycache__" for part in path.parts
                ):
                    if path.is_symlink() or path.suffix in {".pyc", ".pem", ".key"}:
                        raise ValueError(f"Unexpected bundle member {path}")
                    files.add(str(path))
        files.update(
            [
                "CODE.md",
                "README.md",
                "CONTRIBUTING.md",
                "requirements.txt",
                "package.json",
                "package-lock.json",
                "about.md",
            ]
        )
        for name in self.seen:
            if name not in files:
                raise ValueError(f"Source missing from bundle {name}")
            target = self.out / name
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(Path(name).read_bytes())
        with ZipFile(self.out / BUNDLE, "w") as z:
            for name in sorted(files | self.commands.keys()):
                path = self.out / name if name in self.commands else Path(name)
                entry = ZipInfo("inside-inference/" + name, (2026, 12, 29, 0, 0, 0))
                entry.external_attr = (
                    0o100755 if path.stat().st_mode & 0o111 else 0o100644
                ) << 16
                entry.compress_type = ZIP_DEFLATED
                z.writestr(entry, path.read_bytes())

    def pages(self, here, rel, path, info, repo):
        # The build assigns the new page path before requesting its body.
        def a(dest, label):
            return f'<a href="{escape(rel(dest))}">{escape(label)}</a>'

        def panel(name):
            text = (self.out / name).read_text(encoding="utf-8")
            # Keep the space on blank context lines in unified diffs.
            body = escape(text, quote=False).replace(" \n", "&#32;\n")
            short = Path(name).name
            dl = name.replace("/", "-") if name in self.commands else short
            return f'''<div class="snippet"><div><span>{escape(short)}</span><a href="{escape(rel(name))}" download="{escape(dl)}">Download</a><button type="button" data-copy hidden>Copy</button></div><pre tabindex="0"><code>{body}</code></pre></div>'''

        def related(links):
            return "<ul>" + "".join("<li>" + v + "</li>" for v in links) + "</ul>"

        bundle = a(BUNDLE, "Download all chapters’ code and data (ZIP)")
        if here in self.entries:
            ch, _, name, label, title, back, resources = self.entries[here]
            hint = HINT[label]
            if ch == 0 and name.endswith("01.sh"):
                hint = "This command asks the local router for its health. If you have no listener on port 8080 yet, use both setup links below before trying it."
            if ch == 3 and label == "Live lab":
                hint = "Start with the CPU environment and tokenizer setup. Run these commands from the book folder in the same terminal."
            items = []
            for resource in dict.fromkeys(resources):
                file, _, anchor = resource.partition("#")
                if file.endswith(".md"):
                    title_path = info[Path(file)][0]
                    caption = anchor.replace("-", " ").capitalize() or title_path
                    items.append(
                        a(path(file) + ("#" + anchor if anchor else ""), caption)
                    )
                else:
                    caption = Path(file).name
                    if ch == 6 and file.startswith("lab/inference-results/phase06/"):
                        caption = file.split("phase06/", 1)[1]
                    if ch == 7 and file.startswith("examples/draft/repeat/"):
                        caption = "repeat/" + caption
                    if ch == 6 and file.startswith("examples/sglang/schema-repeat/"):
                        caption = "schema-repeat/" + caption
                    items.append(a(full_page(file), caption))
            home = a(back, f"← Chapter {ch} · Return to the example")
            pair = [file for file, row in self.entries.items() if row[0] == ch]
            pos = pair.index(here)
            nav = [
                a(pair[i], side + self.entries[pair[i]][4])
                for i, side in [(pos - 1, "Previous · "), (pos + 1, "Next · ")]
                if 0 <= i < len(pair)
            ]
            body = f"""<nav>{home}</nav><div class="eyebrow">{escape(label)}</div><h1>{escape(title)}</h1>
            <p>{escape(hint)}</p>{panel(name)}<h2 id="files">Files and instructions</h2>{related(items)}
            <p>{bundle}</p><nav>{home}{related(nav)}</nav>"""
        else:
            name = here.removeprefix("code/files/").removesuffix(".html")
            title = Path(name).name
            links = [a(file, caption) for file, caption in self.seen[name].items()]
            home = (
                a(
                    next(iter(self.seen[name])),
                    "← " + next(iter(self.seen[name].values())),
                )
                if len(links) == 1
                else '<a href="#uses">Jump to examples using this file ↓</a>'
            )
            body = f'''<nav>{home}</nav><div class="eyebrow">Complete file</div><h1>{escape(title)}</h1>
            <p>{escape(name)} · <a href="{repo}/blob/main/{escape(name)}">GitHub ↗</a></p>{panel(name)}
            <h2 id="uses">Where this file is used</h2>{related(links)}<p>{bundle}</p>'''
        return title, '<article class="source-page">' + body + "</article>"
