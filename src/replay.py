"""Replay the greedy solution for Figure 1 and recover next-token entropy."""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from src.traces import reference_trace


# Each excerpt is a sequence of exact tokenizer outputs, including leading spaces.
EXCERPTS = {
    51: ("rowTank", [" the", " total", " capacity", " of", " the", " tank"]),
    87: ("rowMath", [" the", " fuel", " efficiency", " is", r" \("]),
    124: ("rowMany", ["Next", ",", " we", " calculate", " how", " many"]),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def excerpt_colors(steps):
    """Generate LaTeX from the fixed strings above only after verifying the tokens."""
    rows = []
    for end, (name, expected) in EXCERPTS.items():
        block = steps[end - len(expected):end]
        actual = [s["candidates"][0]["text"] for s in block]
        require(actual == expected, f"Unexpected tokens ending at {end}: {actual!r}")
        rows.append((name, block, expected))
    peak = max(s["entropy"] for _, block, _ in rows for s in block)
    upper = max(1.1, math.ceil(10 * peak) / 10)
    output = [
        r"\newcommand{\scaleEnd}{" + f"{upper:.1f}" + "}",
        r"\newcommand{\legendtext}{Token entropy in the three excerpts}",
    ]
    for name, block, expected in rows:
        boxes = []
        for s, token in zip(block, expected):
            label = r"\opener" if token == r" \(" else token.strip()
            if s is block[-1]:
                label = r"\textbf{" + label + "}"
            pct = 100 * s["entropy"] / upper
            boxes.append(r"\tokenbox{" + f"{pct:.4f}" + "}{" + label + "}")
        command = "\\" + name
        output.append(r"\newcommand{" + command + "}{" + r"\kern.55pt ".join(boxes) + "}")
    return "\n".join(output) + "\n"


def verify_replay(trace, ref, steps):
    """Check the full sequence, saved entropies and top three candidates."""
    original = trace["reference"]
    require(ref["reference_ids"] == original["reference_ids"], "Generated token IDs changed")
    require(ref["text"] == original["text"] and not ref["argmax_mismatches"], "Reference changed")
    require(len(steps) == original["reasoning_length"] == 211, "Wrong reasoning boundary")
    for pos, step in enumerate(steps, start=1):
        require(step["position"] == pos and 0 <= step["entropy"] < math.inf, f"Bad step {pos}")
        require(step["candidates"][0]["id"] == ref["reference_ids"][pos - 1], f"Bad argmax at {pos}")

    anchors = {}
    require(sorted(s["position"] for s in trace["sites"]) == sorted(EXCERPTS),
            "Expected the three sampled positions shown in Figure 1")
    for saved in trace["sites"]:
        pos = saved["position"]
        step = steps[pos - 1]
        error = abs(step["entropy"] - saved["entropy"])
        require(error <= 1e-5, f"Entropy differs at {pos} by {error:g} nats")
        for old, new in zip(saved["candidates"], step["candidates"], strict=True):
            require(old["id"] == new["id"] and abs(old["probability"] - new["probability"]) <= 1e-5,
                    f"Candidate {old['rank']} changed at {pos}")
        anchors[pos] = {"original_nats": saved["entropy"], "replay_nats": step["entropy"]}
    # The figure keeps its printed labels and branch results when the shading is rebuilt.
    displayed = {pos: round(a["replay_nats"], 3) for pos, a in anchors.items()}
    require(displayed == {51: 0.856, 87: 1.049, 124: 0.687}, "The replay differs from Figure 1")
    fork = next(site for site in trace["sites"] if site["position"] == 124)
    pair = [(c["text"], round(100 * c["probability"], 1)) for c in fork["candidates"][:2]]
    require(pair == [(" many", 56.2), (" far", 43.8)] and round(fork["distance_ab"], 3) == 0.917,
            "The candidate pair differs from Figure 1")
    return anchors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--formal-dir", type=Path, required=True, help="Output directory of src.formal")
    parser.add_argument("--model-dir", type=Path, help="Local snapshot if the original model directory moved")
    parser.add_argument("--output-dir", type=Path, default=Path(os.environ.get("RUN_DIR", "results/replay")))
    args = parser.parse_args()
    out = args.output_dir
    raw = (args.formal_dir / "checkpoints/test-64.json").read_bytes()
    trace = json.loads(raw)
    question = trace["formal_question"]
    require((question["split"], question["row_index"]) == ("test", 64), "Expected GSM8K test row 64")
    cfg = json.loads((args.formal_dir / "formal_protocol.json").read_text())["config"]
    snapshot = args.model_dir or Path(cfg["model"]["snapshot_path"])
    require(torch.cuda.is_available(), "Replay requires a CUDA GPU for BF16 generation")
    gpu = torch.cuda.get_device_name()
    print(f"Replaying test row 64 on {gpu} from {snapshot}")
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        snapshot, local_files_only=True, dtype=torch.bfloat16
    ).eval().to("cuda")
    settings = cfg["decoding"]
    common = dict(settings["common"], bos_token_id=model.generation_config.bos_token_id)
    generation = GenerationConfig(**common, **settings["reference"])
    require(not generation.do_sample, "Expected greedy generation")
    with torch.inference_mode():
        ref, steps = reference_trace(model, tokenizer, trace["input_ids"], generation)
    anchors = verify_replay(trace, ref, steps)
    colors = excerpt_colors(steps)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "token_entropy.csv").open("w", encoding="utf-8", newline="") as stream:
        data = csv.writer(stream)
        data.writerow(["position", "token_id", "token_json", "entropy_nats", "saved_site"])
        for step in steps:
            top = step["candidates"][0]
            data.writerow([step["position"], top["id"], json.dumps(top["text"], ensure_ascii=False),
                           step["entropy"], int(step["position"] in anchors)])
    (out / "replay_colors.tex").write_text(colors)
    report = {
        "status": "verified", "test_row": 64, "checkpoint_sha256": hashlib.sha256(raw).hexdigest(),
        "model_revision": cfg["model"]["revision"], "gpu": gpu, "dtype": str(model.dtype),
        "torch": torch.__version__, "transformers": transformers.__version__,
        "matched_reference_ids": len(ref["reference_ids"]), "reasoning_positions": len(steps),
        "anchors": anchors, "new_branch_rollouts": 0,
    }
    (out / "verified.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Verified all {len(steps)} reasoning positions and three saved entropies. Results in {out}")


if __name__ == "__main__":
    main()
