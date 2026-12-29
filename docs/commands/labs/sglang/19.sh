cat "$R6/online/structure.json"
sed -n '/^def structured(/,/^def counters(/p' "$TOOLS6/probes.py"
