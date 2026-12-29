export ENGINE_LAB="$HOME/Projects/learning/inference-lab/engine-lab"
mkdir -p "$ENGINE_LAB/evidence"
lsof -nP -iTCP:8010 -sTCP:LISTEN
