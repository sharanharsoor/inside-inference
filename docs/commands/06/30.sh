"$SG" -B tools/sglang_cuts.py run --model "$PHASE6_MODEL" --out "$R6/dividers"
python3 -B tools/sglang_cuts.py read "$R6/dividers/cuts.json"
python3 -B tools/sglang_cuts.py fork "$R6/dividers/cuts.json"
