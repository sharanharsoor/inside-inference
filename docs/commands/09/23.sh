umask 077
export BASE="$PWD"
export BOOK="$BASE/lab/inference-learning-workbook"
export P9="$BOOK/assets/phase-09"
RUN="$(mktemp -d "$HOME/capstone.XXXXXXXX")" &&
  export RUN && printf 'Working in %s\n' "$RUN"
