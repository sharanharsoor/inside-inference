docker info --format 'Docker sees {{.Architecture}} and {{.NCPU}} CPUs'
export RUN="$(mktemp -d "$HOME/engine-ch5.XXXXXXXX")"
export scripts="$PWD/lab/inference-learning-workbook/assets/engine-labs"
uv venv --python 3.12 "$RUN/.venv"
export py="$RUN/.venv/bin/python"
uv pip install --python "$py" huggingface_hub==1.33.0
printf 'Results will be under %s\n' "$RUN"
