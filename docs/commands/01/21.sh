ORDER_LAB="$(mktemp -d "$HOME/orders.XXXXXXXX")" &&
export ORDER_LAB &&
bash tools/replay_orders.sh check
