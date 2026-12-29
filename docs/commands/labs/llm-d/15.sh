export EPP_IMAGE=ghcr.io/llm-d/llm-d-router-endpoint-picker:v1.0.0
docker --host unix:///var/run/docker.sock pull --platform linux/arm64 "$EPP_IMAGE"
docker --host unix:///var/run/docker.sock pull --platform linux/arm64 envoyproxy/envoy:v1.35.3
python3 -B -u "$P8/epp_lab.py" "$PHASE8/bin" "$E8/live-epp.json"
python3 -B "$P8/check_epp.py" "$E8/live-epp.json"
