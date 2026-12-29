export RUN7="$(mktemp -d)"
printf 'Results in %s\n' "$RUN7"
ASSETS=lab/inference-learning-workbook/assets
LAB7="$ASSETS/phase-07"
python3 -B "$LAB7/test_verification.py" -v
python3 -B tools/draft_horizon.py --start 1
