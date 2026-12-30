if [ -f "$PWD/lab/inference-learning-workbook/assets/engine-labs/model_snapshot.py" ]; then
  export WORKBOOK="$PWD/lab/inference-learning-workbook"
elif [ -f "$PWD/inference-learning-workbook/assets/engine-labs/model_snapshot.py" ]; then
  export WORKBOOK="$PWD/inference-learning-workbook"
elif [ -f "$PWD/assets/engine-labs/model_snapshot.py" ]; then
  export WORKBOOK="$PWD"
else
  unset WORKBOOK SR_BOOK
  printf '%s\n' 'Open the extracted book or lab folder and run this check again.' >&2
fi
if [ -n "${WORKBOOK:-}" ]; then
  export SR_BOOK="$WORKBOOK"
  ls "$WORKBOOK/assets/engine-labs/model_snapshot.py"
fi
