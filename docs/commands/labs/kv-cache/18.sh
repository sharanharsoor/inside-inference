python3 - <<'PY'
import os
from pathlib import Path
d = Path(os.environ['ENGINE_LAB']) / 'evidence' / 'kv'
prefix = ' '.join(f'Record {i}: a red box contains three blue tokens.' for i in range(65))
(d / 'cold.txt').write_text(prefix + '\nQuestion: summarize the records in six words.')
(d / 'warm.txt').write_text(prefix + '\nQuestion: describe the boxes in six words.')
(d / 'early-change.txt').write_text(prefix.replace('Record', 'Changed', 1) + '\nQuestion: summarize the records in six words.')
(d / 'unrelated.txt').write_text(' '.join(f'Topic {i}: green birds cross the quiet valley.' for i in range(65)) + '\nGive a six-word summary.')
PY
