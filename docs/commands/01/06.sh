export SR_REDIS_CONFIG_FILE="$SR_LAB_DIR/.vllm-sr/storage-secrets/redis.sr-learning.conf"
reader="$SR_BOOK/assets/phase-01/redis_lab.py"
key="sr:response:$first_id"
python3 "$reader" PING &&
python3 "$reader" TYPE "$key" &&
python3 "$reader" TTL "$key"
