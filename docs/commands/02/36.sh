for mode in off exact semantic strict selective; do
  python3 -B tools/route_lab.py "$mode" &&
  python3 -B tools/invoice_update.py run "$mode" \
    "$ROUTING_LAB/update-$mode.json" || break
done
python3 -B tools/invoice_update.py read "$ROUTING_LAB"/update-*.json
