"$SR_LAB_DIR/.venv/bin/python" - <<'PY'
import os
from pathlib import Path
import yaml
p = Path(os.environ['SR_LAB_DIR'])
c = yaml.safe_load((p / 'config.workbook.yaml').read_text())
c['global']['services']['management_api'] = {'bind_address': '0.0.0.0', 'port': 9080}
(p / 'config.workbook.management-9080.yaml').write_text(yaml.safe_dump(c, sort_keys=False))
PY
sr_cli config validate --config "$SR_LAB_DIR/config.workbook.management-9080.yaml"
sr_cli config plan --config "$SR_LAB_DIR/config.workbook.management-9080.yaml" \
  --endpoint http://127.0.0.1:8080 --mode merge
curl --silent --show-error --include --max-time 10 http://127.0.0.1:8080/health
