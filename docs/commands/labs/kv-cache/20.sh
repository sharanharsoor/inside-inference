python3 - <<'PY'
import os
from pathlib import Path
d = Path(os.environ['ENGINE_LAB']) / 'evidence' / 'kv'
for i in range(12):
    text = f'UNIQUE-{i}. ' + ' '.join(f'Case{i} record{j} holds a small object.' for j in range(70))
    (d / f'pressure-{i:02d}.txt').write_text(text + '\nSummarize in six words.')
PY
