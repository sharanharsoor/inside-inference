sh "$P8/test-scorers.sh" "$PHASE8" &&
grep -E '^PASS|^ok' "$PHASE8/scorer-tests.txt" &&
"$PHASE8/bin/score" < "$P8/scores.json" > "$E8/scores.json" &&
"$PHASE8/bin/score" < examples/distributed/candidates.json > "$E8/scored.json" &&
diff -u examples/distributed/scored.json "$E8/scored.json"
