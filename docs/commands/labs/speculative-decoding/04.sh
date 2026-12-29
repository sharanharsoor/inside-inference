python3 -B "$WORKBOOK_DIR/assets/distributed-labs/optimization_models.py" quantization \
  > "$RUN7/quantization.json"
python3 -m json.tool "$RUN7/quantization.json"
