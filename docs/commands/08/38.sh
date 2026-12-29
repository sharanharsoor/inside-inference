sh "$P8/build-adapter.sh" "$PHASE8" &&
python3 -B -u "$P8/kind_lab.py" --autoscale "$PHASE8/bin" "$E8/autoscale.json" &&
python3 -B "$P8/check_scaling.py" "$E8/autoscale.json" &&
python3 -B "$P8/check_evidence.py" "$E8"
