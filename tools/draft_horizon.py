"""Replay draft limits from saved greedy IDs, optionally checking a real CPU target.

Run with no arguments for the standard-library replay. Add --phase3 PATH for
the local Chapter 3 model and environment. This experiment counts work only.
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "lab/inference-results/phase07"
ASSETS = ROOT / "lab/inference-learning-workbook/assets"
sys.path.insert(0, str(ASSETS / "phase-07"))
from verification import propose, verify_greedy  # noqa: E402

EOS = 2  # SmolLM2 <|im_end|> in this recording
MAX_CAP = 8


def require(condition, message):
    if not condition:
        raise ValueError(message)


def replay(prompt, answer, budget, cap, adaptive):
    """Only the verifier can see the saved continuation. Stop at first mismatch."""
    require(0 < len(answer) <= budget and EOS not in answer[:-1], "Invalid stop")
    require(len(answer) == budget or answer[-1] == EOS, "Incomplete reference")
    history = list(prompt)
    cursor = 0
    trace = []
    while cursor < len(answer):
        # Reserve one output slot for a correction, bonus or ordinary prediction.
        # The limit depends on the original budget, never the known EOS location.
        draft = propose(history, min(cap, budget - cursor - 1))
        if EOS in draft:
            draft = draft[: draft.index(EOS)]

        # For an exact greedy target, these prefixes agree up to the mismatch.
        # Later predictions on a wrong branch cannot be inferred from the tape.
        kept = 0
        while kept < len(draft) and draft[kept] == answer[cursor + kept]:
            kept += 1
        emitted = draft[:kept] + [answer[cursor + kept]]
        trace.append(
            {
                "cap": cap,
                "draft": draft,
                "kept": kept,
                "emitted": emitted,
                "fresh": (len(prompt) if not trace else 1) + len(draft),
            }
        )
        cursor += len(emitted)
        history.extend(emitted)
        if adaptive and draft:
            cap = min(MAX_CAP, cap * 2) if kept == len(draft) else 1
    require(history == prompt + answer, "Committed history changed")
    return trace


def compare_record(trace, recorded):
    """Compare both controls with every saved cached run, one call at a time."""
    require(len(trace) == len(recorded["trace"]), "Control call count changed")
    for step, observed in zip(trace, recorded["trace"]):
        for key in ("draft", "kept", "emitted", "fresh"):
            require(step[key] == observed[key], f"Control differs at {key}")


def cpu_target(phase3, data):
    """Load the local model once. Each replay starts with its own empty cache."""
    sys.path.insert(0, str(ASSETS / "phase-05"))
    import torch
    from transfer import identity, load_model
    from transformers import DynamicCache

    key, tokenizer, _ = identity(phase3)
    for field in ("weights_sha256", "config_sha256"):
        require(key[field] == data["identity"][field], f"Different {field}")
    require(tokenizer.eos_token_id == EOS, "Different stop ID")
    for case in data["cases"]:
        ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": case["prompt"]}],
            tokenize=True,
            add_generation_prompt=True,
            return_dict=False,
        )
        require(ids == case["prefix"], "Different prompt IDs")
    model = load_model(phase3)

    @torch.inference_mode()
    def check(prompt, trace):
        cache = DynamicCache(config=model.config)
        history = list(prompt)
        for step in trace:
            draft = step["draft"]
            fresh = history[cache.get_seq_length() :] + draft
            require(len(fresh) == step["fresh"], "Different position count")
            result = model(
                input_ids=torch.tensor([fresh]),
                past_key_values=cache,
                use_cache=True,
                logits_to_keep=len(draft) + 1,
            )
            scores = result.logits[0].argmax(-1).tolist()
            emitted, kept, _ = verify_greedy(draft, scores)
            require(
                emitted == step["emitted"] and kept == step["kept"],
                "Greedy target diverged from the recording",
            )
            cache = result.past_key_values
            require(cache.get_seq_length() == len(history) + len(draft), "Bad growth")
            if kept < len(draft):
                cache.crop(kept - len(draft))
            history.extend(emitted)
            require(cache.get_seq_length() == len(history) - 1, "Bad crop")

    return check


def main(args):
    data = json.loads((DATA / "cached-draft.json").read_text())
    references = json.loads((DATA / "model-lab.json").read_text())["greedy"]
    require(len(data["cases"]) == len(references) == 2, "Expected two prompts")
    check = cpu_target(args.phase3, data) if args.phase3 else None
    print("case     cap     calls  proposed  kept  wasted  fresh")
    for label, case, ref in zip(("copy", "explain"), data["cases"], references):
        prompt, answer = case["prefix"], case["expected"]
        require(
            case["prompt"] == ref["prompt"] and answer == ref["baseline"]["ids"],
            "Full-prefix reference differs",
        )
        for width in (0, 1, 4, 8, "adapt"):
            adaptive = width == "adapt"
            cap = args.start if adaptive else width
            trace = replay(prompt, answer, data["max_new_ids"], cap, adaptive)
            if width in (0, 4):
                for trial in [case["warmup"], *case["trials"]]:
                    compare_record(trace, trial["ordinary" if width == 0 else "draft"])
            if check:
                check(prompt, trace)
            proposed = sum(len(s["draft"]) for s in trace)
            kept = sum(s["kept"] for s in trace)
            wasted = proposed - kept
            fresh = sum(s["fresh"] for s in trace)
            require(len(trace) + kept == len(answer), "Missing prediction")
            require(fresh == len(prompt) + len(answer) - 1 + wasted, "Bad accounting")
            print(
                f"{label:8} {width!s:6} {len(trace):6} {proposed:9} "
                f"{kept:5} {wasted:7} {fresh:6}"
            )
            if adaptive:
                print(
                    "  call:cap/proposed/kept",
                    *(
                        f"{i}:{s['cap']}/{len(s['draft'])}/{s['kept']}"
                        for i, s in enumerate(trace, 1)
                        if s["draft"]
                    ),
                )
    if check:
        print("CPU verified all 10 schedules against saved greedy IDs.")
    else:
        print("Greedy replay only. Caps 0 and 4 matched the archived calls.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--start",
        type=int,
        choices=range(1, MAX_CAP + 1),
        default=MAX_CAP,
        help="Initial adaptive cap (default 8)",
    )
    parser.add_argument("--phase3", type=Path, help="Check with local SmolLM2 on CPU")
    main(parser.parse_args())
