uv venv --python 3.12 "$S6/.venv"
export SG="$S6/.venv/bin/python"
cp "$S6/src/python/pyproject_other.toml" "$S6/src/python/pyproject.toml"
SGLANG_BUILD_RUST_EXTS=none uv pip install --python "$SG" \
  -c "$TOOLS6/apple-py312-constraints.txt" -e "$S6/src/python[srt_mps]"
uv pip check --python "$SG"
"$SG" - <<'PY'
import importlib.metadata as md
import torch
print({pkg: md.version(pkg) for pkg in ("sglang", "torch", "transformers", "mlx")})
print("Torch MPS available", torch.backends.mps.is_available())
print("CPU BF16", torch.ones(2, dtype=torch.bfloat16) @ torch.ones(2, dtype=torch.bfloat16))
PY
