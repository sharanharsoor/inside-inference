uv venv --python 3.12 "$S6/.venv"
cp "$S6/src/python/pyproject_other.toml" "$S6/src/python/pyproject.toml"
SGLANG_BUILD_RUST_EXTS=none uv pip install --python "$SG" \
  -c "$TOOLS6/apple-py312-constraints.txt" -e "$S6/src/python[srt_mps]"
uv pip check --python "$SG"
git -C "$S6/src" apply --check "$TOOLS6/darwin-single-cpu.patch" &&
  git -C "$S6/src" apply "$TOOLS6/darwin-single-cpu.patch"
git -C "$S6/src" diff --exit-code HEAD -- \
  python/sglang/srt/mem_cache/radix_cache.py \
  python/sglang/srt/mem_cache/unified_radix_cache.py \
  python/sglang/srt/mem_cache/unified_cache \
  python/sglang/srt/layers/attention/torch_native_backend.py
