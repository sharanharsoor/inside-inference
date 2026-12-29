measure_phase7 graph-allowed 'Explain what a port is in one sentence.' 1 32
grep -inE 'graph|capture|compil|eager' "$RUN7/eager-server.log" "$RUN7/graph-allowed-server.log"
