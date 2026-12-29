ROUTING_LAB=$(mktemp -d "$HOME/routing.XXXXXXXX") &&
export ROUTING_LAB &&
assets=lab/inference-learning-workbook/assets/phase-02 &&
python3 -B tools/route_lab.py check &&
python3 -B tools/route_lab.py off &&
python3 -B tools/route_questions.py off "$ROUTING_LAB/words.json"
