"""Apply a fixed three-way decision to prompts also used in the router trial."""
import json, os, datetime, time, sys, math
from pathlib import Path
from run_first_decision import QUESTIONS, MODEL_ID, REVISION

def main(lab, dest):
    os.environ["HF_HUB_OFFLINE"]="1"
    manifest=json.loads((lab/"evidence/model-identity.json").read_text())
    assert manifest["repo_id"]==MODEL_ID and manifest["revision"]==REVISION
    assert not dest.exists()
    import torch
    torch.set_num_threads(4)
    from transformers import AutoModel
    cases=json.loads((Path(__file__).resolve().parents[1]/"paired_subjects.json").read_text())
    result=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),repo=MODEL_ID,
                revision=REVISION,questions=QUESTIONS,threads=torch.get_num_threads(),rows=[])
    model=AutoModel.from_pretrained(str((lab/"model").resolve()),trust_remote_code=True,
                                  local_files_only=True,device="cpu",batch_size=1,verify="full")
    for label,expected,text in cases:
        start=time.perf_counter()
        response=model.system_one(state=text,questions=QUESTIONS)["answers"]["subject"]
        elapsed=time.perf_counter()-start
        assert math.isclose(sum(response["probabilities"].values()),1,abs_tol=1e-4)
        row=dict(label=label,expected=expected,text=text,response=response,seconds=elapsed)
        result["rows"].append(row)
        dest.write_text(json.dumps(result,indent=2)+"\n")
        print(label,response["choice"],round(elapsed,2),flush=True)
if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]))
