docker image ls --digests --filter 'reference=ghcr.io/vllm-project/semantic-router/*' \
  | tee "$PHASE0_EVIDENCE/router-image-inventory.txt"
