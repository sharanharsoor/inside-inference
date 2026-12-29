sr_redis() {
  "$SR_LAB_DIR/.venv/bin/python" "$SR_BOOK/assets/phase-01/redis_lab.py" "$@"
}
sr_redis PING
