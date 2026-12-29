export P8="$PWD/lab/inference-learning-workbook/assets/phase-08"
export PHASE8="$(mktemp -d "$HOME/replica-lab.XXXXXXXX")"
test -n "$PHASE8" && test -f "$P8/sim_bridge.go" &&
  export E8="$PHASE8/evidence" && mkdir -p "$E8"
printf '%s\n' "$PHASE8"
python3 --version
go version
df -h "$PHASE8"
