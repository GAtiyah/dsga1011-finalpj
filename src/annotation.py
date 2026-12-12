"""Export blinded semantic annotation sheets and retain the private token mapping."""

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import random
from tempfile import TemporaryDirectory

import pyarrow.parquet as pq
from transformers import AutoTokenizer


LABELS = {
    "same_step": "Only the wording changes. The operation, quantities, objects and conditions stay the same.",
    "changed_step": "The prefix and candidates show a change in the operation, a quantity, an object or a condition.",
    "indeterminate": "A word fragment, punctuation mark or grammatical choice requires more context to classify.",
}


def calibration_items(traces, sites, tokenizer, seed):
    return annotation_items(traces, sites, tokenizer, seed, split="train", count=8)


def annotation_items(traces, sites, tokenizer, seed, *, split, count):
    formal = split == "test"
    row_key = "formal_question" if formal else "pilot_question"
    questions = {t[row_key]["row_index"]: t for t in traces}
    by_question = defaultdict(dict)
    for site in sites:
        index, position = site["row_index"], site["position"]
        if site["split"] != split or position in by_question[index]:
            raise ValueError(f"Expected unique sites from {split}")
        by_question[index][position] = site
    expected = {(i, p) for i, trace in questions.items() for p in trace["sites"]}
    if expected != {(i, p) for i, items in by_question.items() for p in items}:
        raise ValueError("The trace and site files describe different positions")

    salt = "formal:annotation-first" if formal else "pilot:annotation-calibration"
    rng = random.Random(f"{seed}:{salt}")
    sampled = rng.sample(sorted(by_question), min(count, len(by_question)))
    public, private = [], []
    for ordinal, index in enumerate(sampled, start=1):
        position = rng.choice(sorted(by_question[index]))
        site = by_question[index][position]
        trace = questions[index]
        prefix = trace["reference"]["reference_ids"][:position - 1]
        if site["prefix_ids"] != trace["input_ids"] + prefix:
            raise ValueError(f"Inconsistent fork prefix for {split} row {index}, position {position}")
        choices = [c for c in site["candidates"] if c["rank"] in ("A", "B")]
        if sorted(c["rank"] for c in choices) != ["A", "B"]:
            raise ValueError("Expected one A and one B candidate at a selected site")
        rng.shuffle(choices)
        blind_id = f"BL-{ordinal:03d}" if formal else f"CAL-{ordinal:02d}"
        public.append({
            "blind_id": blind_id, "question": trace["question"],
            "prefix": tokenizer.decode(prefix, clean_up_tokenization_spaces=False),
            "candidate_1": choices[0]["text"], "candidate_2": choices[1]["text"], "label": "",
        })
        private.append({
            "blind_id": blind_id, "split": split, "row_index": index, "position": position,
            "display_order": [c["rank"] for c in choices], "token_ids": [c["id"] for c in choices],
        })
    return public, private


def export_calibration(pilot_dir, run_dir):
    protocol = json.loads((pilot_dir / "pilot_protocol.json").read_text())
    if "original_pilot" in protocol:
        raise ValueError("Select the original pilot directory used for the formal prompt")
    cfg = protocol["config"]
    with (pilot_dir / "traces.jsonl").open() as stream:
        traces = [json.loads(line) for line in stream]
    sites = pq.read_table(pilot_dir / "sites.parquet").to_pylist()
    tokenizer = AutoTokenizer.from_pretrained(cfg["model"]["snapshot_path"], local_files_only=True)
    items, key = calibration_items(traces, sites, tokenizer, cfg["sampling"]["seed"])
    destination = run_dir / "calibration"
    provenance = {"pilot_dir": str(pilot_dir.resolve()), "splits_sha256": protocol["splits_sha256"],
                  "seed": cfg["sampling"]["seed"], "items": key}
    publish_sheet(destination, items, provenance)
    print(f"Calibration sheet: {destination / 'sheet.json'} ({len(items)} distinct questions)")


def publish_sheet(destination, items, provenance):
    # Keep an already edited sheet when the same Slurm job is requeued.
    if destination.exists():
        if (json.loads((destination / "private_key.json").read_text()) != provenance
                or not (destination / "sheet.json").is_file()):
            raise ValueError(f"Existing annotation files differ in {destination}")
        saved = json.loads((destination / "sheet.json").read_text())
        if saved["labels"] != LABELS or [dict(row, label="") for row in saved["items"]] != items:
            raise ValueError(f"Existing annotation prompts differ in {destination}")
    else:
        destination.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=destination.parent) as tmp:
            draft = Path(tmp) / "annotation"
            draft.mkdir(mode=0o700)
            (draft / "sheet.json").write_text(json.dumps(
                {"labels": LABELS, "items": items}, ensure_ascii=False, indent=2) + "\n")
            (draft / "private_key.json").write_text(json.dumps(provenance, indent=2) + "\n")
            draft.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-dir", required=True, type=Path)
    args = parser.parse_args()
    export_calibration(args.pilot_dir, Path(os.environ["RUN_DIR"]))
