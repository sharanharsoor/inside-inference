export SR_REDIS_CONFIG_FILE="$PWD/.vllm-sr/storage-secrets/redis.deep-lab.conf"
python3 -B "$BOOK/assets/phase-01/stack_probe.py" base.json
python3 -B "$BOOK/assets/phase-01/retention_control.py" retention.json
"$SR_CLI" config plan --config retention-8081.yaml --endpoint http://127.0.0.1:8380 --mode merge
python3 -B "$BOOK/assets/phase-01/stack_probe.py" planned.json
