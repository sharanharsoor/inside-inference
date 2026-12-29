# Source this file in each lab terminal. Sourcing it never starts a server.
export PHASE54_PORT="${PHASE54_PORT:-8010}"
typeset -g PHASE54_TOOLS="${${(%):-%x}:A:h}"
export ENGINE_LAB="$HOME/Projects/learning/inference-lab/engine-lab"
typeset -g PHASE54_DIR="$ENGINE_LAB/evidence/kv/phase54-${PHASE54_PAIR:-01}"
printf 'Pair folder: %s\n' "$PHASE54_DIR"

phase54_serve() {
  emulate -L zsh
  setopt pipefail
  local cache_flag server_log
  case "$1" in
    off) cache_flag=--disable-prefix-caching ;;
    on)  cache_flag=--enable-prefix-caching ;;
    *) printf 'Usage: phase54_serve off | on\n' >&2; return 2 ;;
  esac
  if lsof -nP -iTCP:"$PHASE54_PORT" -sTCP:LISTEN; then
    printf 'No new server started. Port %s is busy. If this is the previous lab server, stop it with Control-C in its own terminal. Then retry phase54_serve %s.\n' "$PHASE54_PORT" "$1" >&2
    return 1
  fi
  if [[ -e "$PHASE54_DIR/$1" ]]; then
    printf 'Existing %s evidence. Set a fresh PHASE54_PAIR and source the helper again in both terminals.\n' "$1" >&2
    return 1
  fi
  mkdir -p "$PHASE54_DIR" || return 1
  server_log="$(mktemp "$PHASE54_DIR/server-$1-XXXXXX")" || return 1
  printf 'Log: %s\nMode: %s\n' "$server_log" "$cache_flag"
  env -u VLLM_PYTHON HF_HUB_OFFLINE=1 VLLM_METAL_BACKEND=mlx VLLM_MLX_DEVICE=gpu \
    PYTHONUNBUFFERED=1 "$ENGINE_LAB/.venv-metal313/bin/vllm" serve \
    "$ENGINE_LAB/models/qwen05-mlx" \
    --host 127.0.0.1 --port "$PHASE54_PORT" --served-model-name lab-engine \
    --max-model-len 2048 --max-num-seqs 4 --max-num-batched-tokens 512 \
    --kv-cache-memory-bytes "${PHASE54_BYTES:-268435456}" --enable-chunked-prefill \
    --enable-prompt-tokens-details --enable-per-request-metrics \
    --enable-logging-iteration-details "$cache_flag" 2>&1 | tee "$server_log"
}

phase54_measure() {
  "$ENGINE_LAB/.venv-metal313/bin/python" -B "$PHASE54_TOOLS/prefix_compare.py" \
    --pair "$PHASE54_DIR" "$@"
}

phase54_compare() {
  phase54_measure compare
}
