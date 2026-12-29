docker ps -a --format 'table {{.Names}}\t{{.Image}}\t{{.Status}}\t{{.Ports}}' \
  | tee "$PHASE0_EVIDENCE/container-inventory.txt"
