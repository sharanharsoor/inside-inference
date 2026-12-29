curl --include --silent --show-error --max-time 10 \
  http://127.0.0.1:8080/health \
  | tee "$PHASE0_EVIDENCE/management-health.txt"
