# Router terminal, from the isolated directory
curl -fsS http://127.0.0.1:18010/v1/models
curl -fsS http://127.0.0.1:18011/v1/models
mkdir -p models
cp -R "$VELA_DOMAIN" models/Vela-1.0-Encoder-307M-Domain
cp "$BOOK/assets/phase-02/two-real.yaml" .
lab_router_start two-real.yaml
python3 -B "$BOOK/assets/phase-02/paired_routes.py" routed.json
docker logs deep-lab-vllm-sr-router-container 2>&1 | grep '"msg":"routing_decision"'
docker exec deep-lab-vllm-sr-envoy-container tail -n 11 /var/log/envoy_access.log
HF_HUB_OFFLINE=1 "$D3_LAB/.venv/bin/python" -B \
  "$BOOK/assets/phase-02/decision-model/paired.py" "$D3_LAB" d3.json
