python3 "$P8/replica_lab.py" "$PHASE8/bin/sim-bridge" "$E8/replicas.json"
python3 "$P8/replica_lab.py" "$PHASE8/bin/sim-bridge" "$E8/replicas-2.json"
python3 "$P8/replica_lab.py" "$PHASE8/bin/sim-bridge" "$E8/replicas-3.json"
python3 "$P8/draw_reuse.py" "$E8/replicas.json" "$E8/routes.svg"
