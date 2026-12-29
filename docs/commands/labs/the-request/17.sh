docker inspect --format '{{.Name}} actual-image-id={{.Image}} configured-reference={{.Config.Image}}' \
  sr-learning-vllm-sr-router-container sr-learning-vllm-sr-envoy-container \
  | tee "$PHASE0_EVIDENCE/running-container-images.txt"
