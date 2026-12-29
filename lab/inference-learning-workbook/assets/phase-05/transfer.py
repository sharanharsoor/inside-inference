"""Two sequential CPU processes share a 37-position prefix using a local Safetensors file."""
import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
import subprocess
import sys
import tempfile

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"


class CacheMiss(ValueError):
    """Decline this bundle before handing any keys or values to the model."""


def digest(path):
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def identity(phase3):
    import torch
    import transformers
    import safetensors
    from transformers import AutoTokenizer

    previous = json.loads((phase3 / "evidence/tokenization.json").read_text())
    source = phase3 / "model"
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True, trust_remote_code=False)
    messages = [{"role": "user", "content": "Explain how a hash table handles collisions."}]
    ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                        return_dict=False)
    if ids != previous["chat_ids"] or len(ids) != 38:
        raise ValueError("The public 38-position Phase 3 prompt is required.")
    layout = json.loads((source / "config.json").read_text())
    geometry = [layout["num_hidden_layers"], layout["num_key_value_heads"],
                layout["hidden_size"] // layout["num_attention_heads"]]
    if geometry != [30, 3, 64] or layout["model_type"] != "llama":
        raise ValueError("This exercise is specific to the SmolLM2 135M checkpoint.")
    key = {
        "model": previous["model_id"], "recorded_revision": previous["revision"],
        "weights_sha256": digest(source / "model.safetensors"),
        "config_sha256": digest(source / "config.json"),
        "prefix_ids": ids[:-1], "first_position": 0,
        "layout": "batch, KV head, position, head dimension",
        "tensor_shape": [1, 3, 37, 64], "layers": 30, "dtype": "torch.float32",
        "device": "cpu", "attention": "eager", "torch": str(torch.__version__),
        "transformers": transformers.__version__, "safetensors": safetensors.__version__,
    }
    return key, tokenizer, ids


def load_model(phase3):
    import torch
    from transformers import AutoModelForCausalLM

    torch.set_num_threads(2)
    return AutoModelForCausalLM.from_pretrained(
        phase3 / "model", local_files_only=True, trust_remote_code=False,
        attn_implementation="eager", dtype=torch.float32,
    ).cpu().eval()


def validate_tensors(tensors, key):
    expected = {f"layer.{i}.{kind}" for i in range(key["layers"]) for kind in ("k", "v")}
    if set(tensors) != expected:
        raise CacheMiss("incomplete_tensor_set")
    for tensor in tensors.values():
        if list(tensor.shape) != key["tensor_shape"]:
            raise CacheMiss("wrong_shape")
        if str(tensor.dtype) != key["dtype"]:
            raise CacheMiss("wrong_dtype")


def write_bundle(phase3, path):
    import torch
    from safetensors.torch import save_file

    key, _, ids = identity(phase3)
    model = load_model(phase3)
    with torch.inference_mode():
        kv = model(input_ids=torch.tensor([ids[:-1]]), use_cache=True).past_key_values
        tensors = {}
        for i, layer in enumerate(kv.layers):
            tensors[f"layer.{i}.k"] = layer.keys.contiguous()
            tensors[f"layer.{i}.v"] = layer.values.contiguous()
        validate_tensors(tensors, key)
        save_file(tensors, str(path))
    payload = sum(t.numel() * t.element_size() for t in tensors.values())
    return {
        "writer_pid": os.getpid(), "identity": key, "kv_file_sha256": digest(path),
        "cached_positions": kv.get_seq_length(), "tensor_count": len(tensors),
        "tensor_payload_bytes": payload, "safetensors_file_bytes": path.stat().st_size,
        "header_and_length_bytes": path.stat().st_size - payload,
    }


def read_bundle(path, manifest, expected):
    from safetensors.torch import load_file

    if not path.is_file():
        raise CacheMiss("file_missing")
    for field, value in expected.items():
        if manifest["identity"].get(field) != value:
            raise CacheMiss("mismatch_" + field)
    if digest(path) != manifest["kv_file_sha256"]:
        raise CacheMiss("file_digest_mismatch")
    tensors = load_file(str(path), device="cpu")
    validate_tensors(tensors, expected)
    return tensors


def expect_failure(reason, function, *args):
    try:
        function(*args)
    except CacheMiss as ex:
        if str(ex) == reason:
            return reason
        raise
    raise RuntimeError("Expected a rejected bundle for " + reason)


def restore_bundle(phase3, path, manifest):
    import torch
    from transformers import DynamicCache

    key, tokenizer, ids = identity(phase3)
    changed_ids = list(key["prefix_ids"])
    changed_ids[23] = (changed_ids[23] + 1) % tokenizer.vocab_size
    controls = [
        expect_failure("file_missing", read_bundle, path.with_name("absent"), manifest, key),
        expect_failure("mismatch_prefix_ids", read_bundle, path, manifest,
                       dict(key, prefix_ids=changed_ids)),
        expect_failure("mismatch_weights_sha256", read_bundle, path, manifest,
                       dict(key, weights_sha256="different-checkpoint")),
        expect_failure("file_digest_mismatch", read_bundle, path,
                       dict(manifest, kv_file_sha256="wrong-digest"), key),
    ]
    tensors = read_bundle(path, manifest, key)
    sample = tensors["layer.0.k"]
    missing = dict(tensors)
    del missing["layer.0.v"]
    controls.extend([
        expect_failure("incomplete_tensor_set", validate_tensors, missing, key),
        expect_failure("wrong_shape", validate_tensors,
                       {**tensors, "layer.0.k": sample[:, :, :-1, :]}, key),
        expect_failure("wrong_dtype", validate_tensors,
                       {**tensors, "layer.0.k": sample.half()}, key),
    ])

    model = load_model(phase3)
    restored, generated, trace = [], [], []
    with torch.inference_mode():
        cache = DynamicCache(config=model.config)
        for i in range(key["layers"]):
            cache.update(tensors[f"layer.{i}.k"], tensors[f"layer.{i}.v"], i)
        if cache.get_seq_length() != len(ids) - 1:
            raise RuntimeError("Unexpected initial cache length.")
        for step in range(1, 13):
            # The first call consumes only the last prompt token. Later calls
            # each consume the token selected in the preceding iteration.
            pending = (restored or ids)[-1]
            old = cache.get_seq_length()
            result = model(input_ids=torch.tensor([[pending]]),
                           attention_mask=torch.ones(1, old + 1, dtype=torch.long),
                           past_key_values=cache, use_cache=True)
            cache = result.past_key_values
            logits = result.logits[0, -1]
            restored.append(int(logits.argmax()))
            # Independent greedy reference, with its own token history.
            full = torch.tensor([ids + generated])
            reference = model(input_ids=full, use_cache=False).logits[0, -1]
            generated.append(int(reference.argmax()))
            torch.testing.assert_close(logits, reference, atol=1e-4, rtol=1e-4)
            if restored[-1] != generated[-1] or cache.get_seq_length() != old + 1:
                raise RuntimeError("Greedy IDs or cache lengths disagree.")
            trace.append({"step": step, "cached_before": old, "new_input_positions": 1,
                          "cached_after": cache.get_seq_length(), "reference_positions": full.shape[1],
                          "input_id": pending, "selected_id": restored[-1],
                          "max_abs_logit_difference": float((logits - reference).abs().max())})
            if restored[-1] == tokenizer.eos_token_id:
                break
    return {
        "reader_pid": os.getpid(), "rejected_controls": controls,
        "restored_ids": restored, "reference_ids": generated,
        "decoded_text": tokenizer.decode(restored, skip_special_tokens=True),
        "reader_fresh_positions": sum(t["new_input_positions"] for t in trace),
        "reference_positions": sum(t["reference_positions"] for t in trace),
        "all_greedy_ids_equal": restored == generated, "all_step_logits_close": True,
        "max_abs_logit_difference": max(t["max_abs_logit_difference"] for t in trace),
        "atol": 1e-4, "rtol": 1e-4, "trace": trace,
    }


def run(phase3, out):
    out.mkdir(exist_ok=True, parents=True)
    if (out / "roundtrip.json").exists():
        raise FileExistsError("Choose a fresh output directory to preserve the earlier report.")
    with tempfile.TemporaryDirectory(dir=out) as temporary:
        directory = Path(temporary)
        for stage in ("write", "restore"):
            # subprocess.run waits for clean exit before the next interpreter launches.
            subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()),
                            "--phase3", str(phase3), "--out", str(directory),
                            "--stage", stage], check=True)
        writer = json.loads((directory / "write.json").read_text())
        reader = json.loads((directory / "restore.json").read_text())
        if writer["writer_pid"] == reader["reader_pid"]:
            raise RuntimeError("Distinct child PIDs required for this demonstration.")
        size = (directory / "write.json").stat().st_size
    report = {
        "observed_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "Two CPU processes on one host using a temporary local file",
        "writer_exited_before_reader_launch": True, "temporary_bundle_removed": True,
        "manifest_bytes": size, "writer": writer, "reader": reader,
    }
    with (out / "roundtrip.json").open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print("Writer PID", writer["writer_pid"], "exited before reader PID", reader["reader_pid"])
    print("Payload bytes", writer["tensor_payload_bytes"], "File bytes", writer["safetensors_file_bytes"])
    print("Reader positions", reader["reader_fresh_positions"], "Reference positions", reader["reference_positions"])
    print("Matching IDs", reader["all_greedy_ids_equal"], "Maximum logit difference", reader["max_abs_logit_difference"])
    print("Rejected checks", len(reader["rejected_controls"]))
    print("Generated text", reader["decoded_text"])
    print("Saved roundtrip.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase3", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--stage", choices=["write", "restore"], help=argparse.SUPPRESS)
    args = parser.parse_args()
    bundle = args.out / "prompt.safetensors"
    if args.stage is None:
        run(args.phase3, args.out)
    else:
        if args.stage == "write":
            if bundle.exists():
                raise FileExistsError("Use a fresh directory.")
            output = write_bundle(args.phase3, bundle)
        else:
            manifest = json.loads((args.out / "write.json").read_text())
            output = restore_bundle(args.phase3, bundle, manifest)
        with (args.out / (args.stage + ".json")).open("x") as stream:
            json.dump(output, stream, indent=2, allow_nan=False)
            stream.write("\n")
