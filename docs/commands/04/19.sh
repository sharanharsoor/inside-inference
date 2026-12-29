"$py" -B tools/slot_probe.py run \
  --model "$RUN/qwen" --out "$RUN/slots"
"$py" -B tools/slot_probe.py read "$RUN/slots"
