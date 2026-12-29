"$SR_PY" - <<'PY'
import os
from pathlib import Path
import yaml
root = Path(os.environ["PHASE2"])
config = yaml.safe_load((root / "config.exact-cache.yaml").read_text())
for decision in config["routing"]["decisions"]:
    plugin = decision["plugins"][0]["configuration"]
    plugin["mode"] = "semantic"
    plugin["semantic"] = {"similarity_threshold": 0.9}
(root / "config.semantic-cache.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
PY
"$SR_CLI" config validate --config "$PHASE2/config.semantic-cache.yaml"
"$SR_CLI" serve --config "$PHASE2/config.semantic-cache.yaml" \
  --replace-active-config --target docker --runtime docker --minimal \
  --router-image ghcr.io/vllm-project/semantic-router/vllm-sr:v0.4.0 \
  --envoy-image envoyproxy/envoy:v1.35.3 --image-pull-policy never
curl --silent --show-error --max-time 10 http://127.0.0.1:18080/health
export ROUTING_VARIANT=semantic-cache
"$SR_PY" "$PHASE2/probe_routes.py"
