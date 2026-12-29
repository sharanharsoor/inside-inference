(
  printf 'Full Qwen CPU model directory? '
  IFS= read -r CPU_MODEL
  export CPU_MODEL PHASE54_PORT=18010 CPU_BATCH_BUDGET=512
  sh lab/inference-learning-workbook/assets/engine-labs/cpu_engine.sh on
)
