sh "$P8/build-adapter.sh" "$PHASE8"
python3 -B -u "$P8/kind_lab.py" --autoscale "$PHASE8/bin" "$E8/autoscale.json"
python3 "$P8/check_scaling.py" "$E8/autoscale.json"
python3 "$P8/draw_scaling.py" "$E8/autoscale.json" "$E8/scaling.svg"
