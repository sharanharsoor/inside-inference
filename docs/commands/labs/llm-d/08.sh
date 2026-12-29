python3 - "$E8/kind.json" <<'PY'
import json, sys
run = json.load(open(sys.argv[1]))
first = run['solo'][0]['pod']
for key in ['pair', 'settled']:
    print(key, ''.join('A' if r['pod'] == first else 'B' for r in run[key]))
for key in ['metrics_after_pair', 'metrics_after_settled']:
    print(key, run[key])
PY
