# Contributing to Inside Inference

One way to improve this book is to point to the exact sentence where you lost the thread. Another is to bring a counterexample. Both are useful.

## Report a correction

[Open an issue](https://github.com/sharanharsoor/inside-inference/issues/new) with the section link, the claim you expected to verify and what you found. A proposed sentence, public source link or small synthetic input helps. Remove personal paths, internal addresses, identifying headers, production prompts and credentials before posting. If the issue involves private information, omit the material from the public report.

## Make an edit

1. Fork the repository and create a branch for one change. Edit the Markdown in `chapters/`, `notes/`, `about.md` or the workbook in `lab/`. Keep the short opening question accessible to a first-time reader. Introduce acronyms at first use.
2. Link a claim to the experiment or the relevant source line at a specific revision. Identify what you observed, what you inferred and which alternative explanation the control rules out. Use the original paper, project documentation or code for implementation details. A report from another machine belongs beside its test conditions.
3. For a figure, include the editable source, a descriptive caption and the numerical result in text. The site renders Mermaid fences at build time. Edit the generated illustrations through `tools/*_figures.py`, `tools/illustrate.py` and `tools/trials.py`. The [visual index](notes/atlas.md) links the drawings to their chapters. Reader styles and behavior live in `theme/`.
4. Rebuild, review the diff and open a pull request. Include the source edit and the regenerated files. GitHub Pages serves `docs/` from `main`. The builder replaces that directory on each run.

## Rebuild and preview

The original build used Python 3.12, Node.js 26 and npm 10. Building the reader needs no running inference engine. Run from the repository root.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
npm ci --ignore-scripts
.venv/bin/python -B tools/build.py
.venv/bin/python -B tools/check.py
.venv/bin/python -m http.server 8000 --bind 127.0.0.1 --directory docs
```

Keep the command or output in its Markdown fence. The build moves chapter code to a separate page and leaves results in the article. Update the one-based fence numbers in the corresponding `tools/example_*.py` module when inserting or removing examples. Count diagrams when numbering and leave their entries out. Give each code example a short title and link the source files, setup and recorded data. Check the Source link on the result it produced. For a new offline result, register the reader and its arguments in `tools/check_code.py`. The checker runs only the listed programs and compares their stdout to the text in the chapter. The workbook archive is independent of the complete code ZIP.

Open [the preview](http://127.0.0.1:8000/). Check a narrow screen, keyboard navigation, code blocks and the links between article, lab and evidence. The checker verifies local references, diagrams, the search index and download contents. Check the external sources you changed separately.

## Submit a measurement

Write down a prediction before the command. Record the machine, runtime, model revision, cache state, input and output lengths, warm-ups, synchronization and timing boundary. Include a negative control and raw trials. For example, a streaming client's first nonempty text chunk can arrive after the engine selects its first token. Name the event the clock actually measured.

Keep new results separate from historical runs. Provide a small offline check that can detect an incorrect interpretation. If hardware was unavailable, describe the unrun procedure explicitly. Simulations and live experiments each deserve clear labels.

If you intentionally change `lab/`, review all files first, including untracked ones. Keep private data, weights, environments and temporary files outside this directory. The site includes its entire contents in a public ZIP. Regenerate the checksum list only after reviewing the changes.

```sh
python3 -B - <<'PY'
from pathlib import Path
from hashlib import sha256

root = Path("lab")
manifest = root / "SHA256SUMS"
files = sorted(p for p in root.rglob("*") if p.is_file() and p != manifest)
assert not any(p.is_symlink() for p in root.rglob("*"))
manifest.write_text("".join(
    f"{sha256(p.read_bytes()).hexdigest()}  {p.relative_to(root).as_posix()}\n"
    for p in files
))
PY
python3 -B lab/inference-learning-workbook/check_results.py
python3 -B lab/inference-learning-workbook/rebuild_traces.py
python3 -B lab/inference-learning-workbook/validate_workbook.py
```

When inserting an example before an existing one, preserve old code links and downloadable command names. In `tools/reader_code.py`, `INSERTIONS` records the preceding original example number and the number of added fences, including output. Supply an explicit tuple of suffixes to insert between existing lettered examples. Count only non-Mermaid fences for worksheets. Check that earlier links still lead to the same command after rebuilding.

Rebuild the site after a lab change. In the pull request, list the checks you ran and any conditions you could not test.
