sh "$P8/test-scorers.sh" "$PHASE8"
grep -E '^PASS|^ok' "$PHASE8/scorer-tests.txt"
"$PHASE8/bin/score" < "$P8/scores.json" > "$E8/scores.json"
python3 -m json.tool "$E8/scores.json"
