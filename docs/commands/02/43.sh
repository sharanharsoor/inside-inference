python3 -B tools/route_lab.py tutors &&
python3 -B "$assets/paired_routes.py" "$ROUTING_LAB/routed.json" &&
python3 -B tools/tutor_check.py run "$ROUTING_LAB/tutors.json"
