export WORKBOOK_DIR="$PWD"
export P8="$WORKBOOK_DIR/assets/phase-08"
export PHASE8="$HOME/Projects/learning/inference-lab/phase-08"
export E8="$PHASE8/evidence"
mkdir -p "$E8"
test -f "$P8/sim_bridge.go"
python3 --version
go version
df -h "$PHASE8"
sh "$P8/build-bridge.sh" "$PHASE8"
