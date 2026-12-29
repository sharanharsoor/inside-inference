# A
export PHASE54_PORT=18010
sh "$BOOK/assets/engine-labs/cpu_engine.sh" pressure 2>&1 | tee "$RUN/32.log"
