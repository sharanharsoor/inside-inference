if [ -n "${SR_RESPONSE_KEY:-}" ]; then
  sr_redis TYPE "$SR_RESPONSE_KEY"
  sr_redis TTL "$SR_RESPONSE_KEY"
  if sr_redis GET "$SR_RESPONSE_KEY" > "$SR_EVIDENCE/turn-a.redis.pending.json" &&
    "$SR_LAB_DIR/.venv/bin/python" -m json.tool "$SR_EVIDENCE/turn-a.redis.pending.json"; then
    mv "$SR_EVIDENCE/turn-a.redis.pending.json" "$SR_EVIDENCE/turn-a.redis.json"
  else
    printf '%s\n' 'STOP: retrieval failed or returned no valid JSON object. Inspect TYPE, TTL and command errors before continuing.' >&2
  fi
else
  printf '%s\n' 'STOP: no validated response key.' >&2
fi
