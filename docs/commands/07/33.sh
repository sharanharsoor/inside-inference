HF_HUB_OFFLINE=0 "$py" -B - <<'PY'
from huggingface_hub import hf_hub_download
import os
from pathlib import Path
hf_hub_download(repo_id="HuggingFaceTB/SmolLM2-135M-Instruct",
    revision="12fd25f77366fa6b3b4b768ec3050bf629380bac",
    filename="model.safetensors", local_dir=Path(os.environ["PHASE3"]) / "model")
PY
