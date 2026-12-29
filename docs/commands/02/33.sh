for mode in off exact semantic; do
  python3 -B tools/route_lab.py "$mode" &&
  python3 -B "$assets/invoice_control.py" \
    "$ROUTING_LAB/bill-$mode-17.json" 17 || break
done
