"$SR_LAB_DIR/.venv/bin/python" - <<'PY'
import os
from pathlib import Path
import yaml
p = Path(os.environ['SR_LAB_DIR'])
c = yaml.safe_load((p / 'config.workbook.yaml').read_text())
c['providers']['defaults']['model'] = 'fixture-lab'
c['providers']['models'] = [{'name': 'fixture-lab', 'api_format': 'openai', 'backend_refs': [{'name': 'primary', 'provider': 'vllm', 'endpoint': 'host.docker.internal:18000', 'protocol': 'http', 'weight': 100}]}]
c['routing']['modelCards'] = [{'name': 'fixture-lab'}]
c['routing']['decisions'][0]['modelRefs'] = [{'model': 'fixture-lab', 'use_reasoning': False}]
(p / 'config.workbook.fixture.yaml').write_text(yaml.safe_dump(c, sort_keys=False))
PY
sr_cli config validate --config "$SR_LAB_DIR/config.workbook.fixture.yaml"
sr_cli serve --config "$SR_LAB_DIR/config.workbook.fixture.yaml" --replace-active-config \
  --target docker --runtime docker --minimal \
  --router-image ghcr.io/vllm-project/semantic-router/vllm-sr:v0.4.0 \
  --envoy-image envoyproxy/envoy:v1.35.3 --image-pull-policy ifnotpresent
