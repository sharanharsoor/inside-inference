cli_home="$(mktemp -d "$HOME/order-cli.XXXXXXXX")" &&
uv venv --python 3.12 "$cli_home/.venv" &&
uv pip install --python "$cli_home/.venv/bin/python" 'vllm-sr==0.4.0' &&
export SR_CLI="$cli_home/.venv/bin/vllm-sr"
