python3 -B -u "$P8/epp_lab.py" --prefix "$PHASE8/bin" "$E8/live-prefix.json"
python3 -B "$P8/check_epp.py" "$E8/live-prefix.json"
python3 -B "$P8/draw_prefix.py" "$E8/live-prefix.json" "$E8/prefix.svg"
