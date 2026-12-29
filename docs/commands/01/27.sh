grep -n 'port: 808' "$ORDER_LAB/router"/retention-808?.yaml
bash tools/replay_orders.sh plan
cat "$ORDER_LAB/router/merge-plan.json"
