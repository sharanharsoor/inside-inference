(
  set -e
  set -o pipefail
  command -v uv >/dev/null
  test ! -e "$ENGINE_LAB/release-installer/scripts/lib.sh"
  VLLM_METAL_PYTHON=3.13 \
  VLLM_METAL_VENV="$ENGINE_LAB/.venv-metal313" \
    bash "$ENGINE_LAB/release-installer/install.sh" --stable \
    2>&1 | tee "$ENGINE_LAB/evidence/metal-install.log"
)
