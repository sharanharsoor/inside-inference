python3 -B -u "$P8/epp_lab.py" "$PHASE8/bin" "$E8/live-epp.json" &&
python3 -B "$P8/check_epp.py" "$E8/live-epp.json" &&
python3 -B -u "$P8/epp_lab.py" --watch "$PHASE8/bin" "$E8/live-membership.json" &&
python3 -B "$P8/check_epp.py" "$E8/live-membership.json"
