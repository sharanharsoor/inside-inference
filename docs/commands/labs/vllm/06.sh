export ENGINE_LAB="$HOME/Projects/learning/inference-lab/engine-lab"
export WORKBOOK="$HOME/inference-learning-workbook"
uv --version
mkdir -p "$ENGINE_LAB/release-installer" "$ENGINE_LAB/evidence"
cp "$ENGINE_LAB/src/vllm-metal/install.sh" "$ENGINE_LAB/release-installer/install.sh"
shasum -a 256 "$ENGINE_LAB/release-installer/install.sh" \
  > "$ENGINE_LAB/evidence/metal-installer-sha256.txt"
if [ ! -d "$ENGINE_LAB/.venv-metal313" ]; then
  uv venv --python 3.13 --seed "$ENGINE_LAB/.venv-metal313"
fi
"$ENGINE_LAB/.venv-metal313/bin/python" --version
