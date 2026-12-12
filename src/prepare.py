"""Check the pinned Rusty snapshots and write the question-level study splits."""

import argparse
import hashlib
import json
import os
import platform
import random
from importlib.metadata import version
from pathlib import Path

import torch
import yaml
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer


def sample_questions(split, population, count, seed, folds=None):
    # A change to one split's sample size should not change the other split.
    rng = random.Random(f"{seed}:{split}")
    indices = rng.sample(range(population), count)
    rows = []
    for order, index in enumerate(indices):
        row = {"split": split, "row_index": index, "order": order + 1}
        if folds is not None:
            row["fold"] = order % folds + 1
        rows.append(row)
    return rows


def check_model(snapshot, question, instruction):
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    special_ids = {
        token: tokenizer.convert_tokens_to_ids(token)
        for token in ("<|im_end|>", "<|endoftext|>")
    }
    if special_ids != {"<|im_end|>": 151645, "<|endoftext|>": 151643}:
        raise ValueError(f"Unexpected Qwen token IDs: {special_ids}")

    messages = [{"role": "user", "content": question + "\n\n" + instruction}]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    input_ids = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_tensors="pt"
    )
    model = AutoModelForCausalLM.from_pretrained(
        snapshot, local_files_only=True, dtype=torch.bfloat16
    ).eval()
    with torch.inference_mode():
        logits = model(input_ids=input_ids, logits_to_keep=1, use_cache=False).logits
    if logits.shape != (1, 1, model.config.vocab_size) or not torch.isfinite(logits).all():
        raise ValueError("The cached model did not produce one finite logit per vocabulary entry")

    return {
        "prompt": prompt,
        "input_ids": input_ids[0].tolist(),
        "special_token_ids": special_ids,
        "model_type": model.config.model_type,
        "device": str(logits.device),
        "model_dtype": str(model.dtype),
        "next_token_argmax": logits[0, 0].argmax().item(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("study.yaml"))
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())

    dataset = config["dataset"]
    files = {
        split: str(Path(dataset["snapshot_path"]) / filename)
        for split, filename in dataset["data_files"].items()
    }
    data = load_dataset("parquet", data_files=files)
    sizes = {split: len(rows) for split, rows in data.items()}
    if sizes != {"train": 7473, "test": 1319}:
        raise ValueError(f"Unexpected GSM8K main split sizes: {sizes}")
    for split, rows in data.items():
        if not {"question", "answer"} <= set(rows.column_names):
            raise ValueError(f"Missing GSM8K columns in {split}: {rows.column_names}")

    sampling = config["sampling"]
    seed = sampling["seed"]
    pilot = sample_questions("train", sizes["train"], sampling["pilot_questions"], seed)
    formal = sample_questions(
        "test", sizes["test"], sampling["formal_questions"], seed, folds=sampling["folds"]
    )
    first_row = pilot[0]["row_index"]
    check = check_model(
        config["model"]["snapshot_path"],
        data["train"][first_row]["question"],
        config["prompt_instruction"],
    )

    manifest = {
        "dataset": dataset["repo_id"],
        "revision": dataset["revision"],
        "config": dataset["config"],
        "seed": seed,
        "split_sizes": sizes,
        "pilot": pilot,
        "formal": formal,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    split_bytes = (json.dumps(manifest, indent=2) + "\n").encode()
    checksum = hashlib.sha256(split_bytes).hexdigest()
    environment = {
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "hostname": platform.node(),
        "python": platform.python_version(),
        "packages": {p: version(p) for p in ("torch", "transformers", "datasets", "PyYAML")},
        "model": config["model"],
        "dataset": dataset,
        "splits_sha256": checksum,
        "smoke_test": {"split": "train", "row_index": first_row, **check},
    }
    # Publish each complete file inside the job-specific output directory.
    for name, content in (
        ("splits.json", split_bytes),
        ("environment.json", (json.dumps(environment, indent=2) + "\n").encode()),
    ):
        temporary = args.output_dir / (name + ".tmp")
        temporary.write_bytes(content)
        temporary.replace(args.output_dir / name)
    print(f"Offline forward OK on {check['device']} for train row {first_row}.")
    print(f"Prepared {len(pilot)} pilot and {len(formal)} formal questions, {sampling['folds']} folds.")
    print(f"splits.json SHA-256 {checksum}")
    print(f"Output directory: {args.output_dir}")


if __name__ == "__main__":
    main()
