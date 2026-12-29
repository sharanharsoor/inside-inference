lsof -nP -iTCP -sTCP:LISTEN \
  | tee "$PHASE0_EVIDENCE/host-listeners.txt"
