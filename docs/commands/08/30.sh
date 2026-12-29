sh "$P8/build-bridge.sh" "$PHASE8" &&
for name in replicas replicas-2 replicas-3
do
  python3 -B "$P8/replica_lab.py" "$PHASE8/bin/sim-bridge" "$E8/$name.json" || break
done
