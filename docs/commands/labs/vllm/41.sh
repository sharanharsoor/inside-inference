CPU_BATCH_BUDGET="$BUDGET" PHASE54_PORT=18010 sh "$TOOLS/cpu_engine.sh" off \
  2>&1 | tee "$CHUNKS/evidence/phase48-$BUDGET.log"
