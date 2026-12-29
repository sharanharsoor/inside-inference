"$py" -B "$scripts/time_prefill_decode.py" --lab "$PHASE3" --repetitions 3
"$py" -B "$scripts/inspect_sampling.py" --lab "$PHASE3" --draws 20 --seed 123
"$py" -B "$scripts/generate_sampling.py" --lab "$PHASE3" --max-new-tokens 24
ls -lh "$PHASE3/evidence"
