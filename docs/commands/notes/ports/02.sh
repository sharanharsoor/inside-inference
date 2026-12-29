python3 -B - <<'PY'
import cli
from hashlib import sha256
from pathlib import Path
source = Path(cli.__file__).with_name("local_stack_config.py")
print(cli.__version__, sha256(source.read_bytes()).hexdigest()[:12])
PY
