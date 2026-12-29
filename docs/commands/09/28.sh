export XDG_STATE_HOME="$RUN/state" XDG_CACHE_HOME="$RUN/cache"
mkdir "$XDG_STATE_HOME" "$XDG_CACHE_HOME"
uv venv --python 3.12 "$RUN/cli" &&
uv pip install --python "$RUN/cli/bin/python" 'vllm-sr==0.4.0' &&
export SR_CLI="$RUN/cli/bin/vllm-sr" &&
"$SR_CLI" --version
