for mode in off exact semantic relaxed; do
  cp "$BOOK/../inference-results/phase02/$mode.yaml" .
  lab_router_start "$mode.yaml" || break
  python3 -B "$BOOK/assets/phase-02/cache_trials.py" "$mode-full.json" || break
done
for case_id in off17 exact17 semantic17 semantic18; do
  mode=${case_id%??}
  first=${case_id#"$mode"}
  lab_router_start "$mode.yaml" || break
  python3 -B "$BOOK/assets/phase-02/invoice_control.py" "$case_id.json" "$first" || break
done
"$SR_CLI" stop
