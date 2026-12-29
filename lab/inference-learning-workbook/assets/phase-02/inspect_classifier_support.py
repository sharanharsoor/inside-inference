"""Learner-run image metadata probe; no model imports, downloads or inference."""

from __future__ import annotations

import ast
import importlib.metadata
import importlib.util
import json
from pathlib import Path


SENSITIVE = ("auth", "password", "secret", "credential", "api_key", "access_token", "hf_token")


def safe_name(name):
    return name.lower() not in ("token", "key") and not any(part in name.lower() for part in SENSITIVE)


def read_small(path):
    if path.stat().st_size > 2_000_000:
        raise ValueError("Source exceeds probe size limit")
    return path.read_text(encoding="utf-8")


def fields(definition, selected=None):
    result = {}
    for name, prop in sorted(definition.get("properties", {}).items()):
        if not safe_name(name) or (selected and not selected(name.lower())):
            continue
        detail = {}
        default = prop.get("default")
        if "default" in prop and (default is None or isinstance(default, (str, bool, int, float))):
            detail["default"] = default[:120] if isinstance(default, str) else default
        variants = [prop] + prop.get("anyOf", []) + prop.get("allOf", [])
        refs = [v["$ref"] for v in variants if isinstance(v, dict) and "$ref" in v]
        if refs:
            detail["refs"] = refs[:4]
        result[name] = detail
        if len(result) == 24:
            break
    return result


def main():
    root = Path("/app/cli")
    try:
        spec = importlib.util.find_spec("cli")
        if spec and spec.submodule_search_locations:
            root = Path(next(iter(spec.submodule_search_locations)))
        elif spec and spec.origin:
            root = Path(spec.origin).parent
    except (ImportError, ValueError, OSError, StopIteration):
        pass
    report = {"cli_path": str(root), "schema_present": False}
    schema = root / "config_schema" / "router-config-v0.3.schema.json"
    try:
        document = json.loads(read_small(schema))
        definitions = document.get("$defs", document.get("definitions", {}))
        report["schema_present"] = True
        report["system_model_fields"] = fields(definitions.get("CanonicalSystemModels", {}),
            lambda n: any(word in n for word in ("domain", "category", "classification", "classifier")))
        names = sorted((n for n in definitions if safe_name(n) and any(word in n.lower()
            for word in ("domain", "category", "classification"))),
            key=lambda n: (n != "CanonicalCategoryModule", n))
        report["domain_definitions"] = {n: fields(definitions[n]) for n in names[:8]}
        names = [n for n in sorted(definitions) if safe_name(n) and "classifier" in n.lower()]
        report["classifier_container_keys"] = {
            n: [k for k in definitions[n].get("properties", {}) if safe_name(k)][:24]
            for n in names[:8]}
    except (OSError, ValueError, TypeError, AttributeError):
        report["schema_status"] = "absent, unreadable or unsupported; no model-support verdict"
    literals = {}
    for name in ("consts.py", "model_runtime_defaults.py"):
        try:
            for node in ast.parse(read_small(root / name)).body:
                if not isinstance(node, (ast.Assign, ast.AnnAssign)):
                    continue
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                for target in targets:
                    key = target.id if isinstance(target, ast.Name) else ""
                    if (safe_name(key) and not any(w in key for w in ("ENV", "TOKEN", "KEY")) and any(w in key for w in
                        ("DOMAIN", "CATEGORY", "MMBERT", "MODERNBERT")) and any(w in key for w in
                        ("MODEL", "PATH", "REPO", "VARIANT")) and isinstance(node.value, ast.Constant)
                        and isinstance(node.value.value, str) and len(literals) < 15):
                        literals[key] = node.value.value[:160]
        except (OSError, ValueError, SyntaxError):
            pass
    report["model_default_literals"] = literals
    report["native_files"] = {}
    for base in map(Path, ("/app", "/app/lib", "/usr/local/lib")):
        try:
            names = sorted({p.name for pattern in ("*candle*.so*", "*model*runtime*.so*",
                "*candle*.dylib", "*model*runtime*.dylib") for p in base.glob(pattern) if p.is_file()})[:12]
            report["native_files"][str(base)] = {"directory_exists": base.is_dir(), "files": names}
        except OSError:
            report["native_files"][str(base)] = {"status": "metadata unavailable"}
    report["expected_files"] = {}
    for path in map(Path, ("/usr/local/bin/router", "/usr/local/lib/libonnx_semantic_router.so")):
        try:
            report["expected_files"][str(path)] = {"basename": path.name, "is_file": path.is_file()}
        except OSError:
            report["expected_files"][str(path)] = {"status": "metadata unavailable"}
    report["package_versions"] = {}
    for name in ("vllm-sr", "vllm-sr-model-runtime"):
        try:
            report["package_versions"][name] = importlib.metadata.version(name)
        except (importlib.metadata.PackageNotFoundError, OSError, ValueError):
            report["package_versions"][name] = None
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
