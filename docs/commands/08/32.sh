export PLUGINS="$PHASE8/go/pkg/mod/github.com/llm-d/llm-d-router@v1.0.0/pkg/epp/framework/plugins"
sed -n '84,117p' "$PLUGINS/scheduling/scorer/queuedepth/queue.go"
sed -n '134,171p' "$PLUGINS/scheduling/scorer/prefix/plugin.go"
python3 -B "$P8/scored_route.py" "$PHASE8/bin" "$E8/scored-route.json"
