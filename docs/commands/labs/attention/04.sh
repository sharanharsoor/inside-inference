export SR_BOOK="$HOME/inference-learning-workbook"
export PHASE3="$HOME/Projects/learning/inference-lab/inference-foundations"

"$PHASE3/.venv/bin/python" - <<'PY'
import os
from pathlib import Path
from huggingface_hub import hf_hub_download
path = hf_hub_download(
    repo_id="HuggingFaceTB/SmolLM2-135M-Instruct",
    revision="12fd25f77366fa6b3b4b768ec3050bf629380bac",
    filename="model.safetensors",
    local_dir=Path(os.environ["PHASE3"]) / "model",
)
print("Downloaded weight file:", path)
print("Model execution has not been tested by this download.")
PY
