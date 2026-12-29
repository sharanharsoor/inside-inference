test "$VLLM_SR_STACK_NAME" = sr-capstone && "$SR_CLI" stop
lsof -nP -iTCP:18010 -sTCP:LISTEN || true
