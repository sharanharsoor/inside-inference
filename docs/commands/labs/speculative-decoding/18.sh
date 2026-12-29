python3 -B "$WORKBOOK_DIR/assets/distributed-labs/optimization_models.py" speculation \
  > "$RUN7/speculation.json"
python3 -m json.tool "$RUN7/speculation.json"
