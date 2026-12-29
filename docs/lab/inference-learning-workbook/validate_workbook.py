"""Validate authored workbook artifacts without executing any lab command.

Checks local Markdown targets, fences, shell parseability, Python syntax and
JSON examples. It does not install software, import helper modules, start
servers, inspect credentials, or contact any service.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
import re
import subprocess
import tempfile
from urllib.parse import unquote


ROOT = Path(__file__).resolve().parent


def main() -> None:
    failures: list[str] = []
    counts = {"markdown_files": 0, "shell_blocks": 0, "python_heredocs": 0,
              "python_files": 0, "json_examples": 0, "local_links": 0}
    for path in sorted(ROOT.rglob("*.md")):
        counts["markdown_files"] += 1
        content = path.read_text()
        if chr(0x2014) in content:
            failures.append(f"{path.name}: prohibited punctuation")
        if len(re.findall(r"^```", content, re.M)) % 2:
            failures.append(f"{path.name}: unbalanced code fences")
        for match in re.finditer(r"^```([^\n]*)\n(.*?)^```\s*$", content, re.M | re.S):
            language, body = match.group(1).strip(), match.group(2)
            line = content[:match.start()].count("\n") + 1
            try:
                if language in {"bash", "sh", "shell", "zsh"}:
                    with tempfile.NamedTemporaryFile(mode="w", suffix=".sh") as stream:
                        stream.write(body)
                        stream.flush()
                        result = subprocess.run(["zsh", "-f", "-n", stream.name], capture_output=True, text=True)
                    if result.returncode:
                        failures.append(f"{path.name}:{line}: shell syntax: {result.stderr.strip()}")
                    counts["shell_blocks"] += 1
                    for here in re.finditer(r"<<[ \t]*['\"]?(PY[A-Z0-9_]*)['\"]?[ \t]*\n(.*?)^\1[ \t]*$", body, re.M | re.S):
                        ast.parse(here.group(2), filename=f"{path.name}:{line}")
                        counts["python_heredocs"] += 1
                    for here in re.finditer(r"<<[ \t]*['\"]?(JSON[A-Z0-9_]*)['\"]?[ \t]*\n(.*?)^\1[ \t]*$", body, re.M | re.S):
                        json.loads(here.group(2))
                        counts["json_examples"] += 1
                elif language in {"python", "py"}:
                    ast.parse(body, filename=f"{path.name}:{line}")
                elif language == "json":
                    json.loads(body)
                    counts["json_examples"] += 1
            except (SyntaxError, json.JSONDecodeError) as error:
                failures.append(f"{path.name}:{line}: {error}")
        for target in re.findall(r"!?\[[^\]]*\]\(([^)]+)\)", content):
            target = target.strip().strip("<>")
            if target.startswith(("https://", "http://", "mailto:", "#")):
                continue
            target = unquote(target.split("#", 1)[0])
            if not target:
                continue
            counts["local_links"] += 1
            linked = Path(target) if target.startswith("/") else path.parent / target
            if not linked.exists():
                failures.append(f"{path.name}: missing local link {target}")
    for path in sorted(ROOT.rglob("*.py")):
        try:
            source = path.read_text()
            ast.parse(source, filename=str(path))
            if chr(0x2014) in source:
                failures.append(f"{path.name}: prohibited punctuation")
            counts["python_files"] += 1
        except SyntaxError as error:
            failures.append(str(error))
    phases = sorted(path.name for path in ROOT.glob("phase-*.md"))
    print(json.dumps({"counts": counts, "phase_files": phases, "failures": failures}, indent=2))
    raise SystemExit(bool(failures))


if __name__ == "__main__":
    main()
