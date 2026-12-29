export SR_BOOK="$HOME/inference-learning-workbook"

docker exec -i sr-routing-vllm-sr-router-container python3 - \
  < "$SR_BOOK/assets/phase-02/inspect_classifier_support.py"
