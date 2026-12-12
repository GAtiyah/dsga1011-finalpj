"""Collect reference trajectories and select eligible fork positions."""

import argparse
import hashlib
import json
import math
import os
import random
import re
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from src.answers import NUMBER, parse_answer
from src.rollouts import sample_group, stopped_row


CONTEXT_LAYER = 14  # hidden_states[0] contains embeddings.


def context_states_ab(model, site):
    ids = [site["prefix_ids"] + [c["id"]] for c in site["candidates"][:2]]
    pair = torch.tensor(ids, device=model.device)
    output = model.model(pair, use_cache=False, output_hidden_states=True)
    return output.hidden_states[CONTEXT_LAYER][:, -1, :]


def context_distance_ab(model, site):
    a, b = context_states_ab(model, site).float().unbind()
    return (1 - F.cosine_similarity(a, b, dim=0)).item()


def render_question(tokenizer, question, instruction):
    messages = [{"role": "user", "content": question + "\n\n" + instruction}]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
    return prompt, ids


def reasoning_length(tokenizer, ids, text, boundary):
    # Use the original tokenization even if a token straddles the marker.
    reasoning = text[:boundary]
    for end in range(len(ids), 0, -1):
        prefix = tokenizer.decode(ids[:end], clean_up_tokenization_spaces=False)
        if reasoning.startswith(prefix):
            return end
    return 0


def select_sites(steps, eligible_id, fraction, threshold, rng, limit):
    count = math.ceil(len(steps) * fraction)
    top = sorted(steps, key=lambda step: (-step["entropy"], step["position"]))[:count]
    eligible = []
    for step in top:
        a, b, _ = step["candidates"]
        if b["probability"] >= threshold and a["id"] in eligible_id and b["id"] in eligible_id:
            eligible.append(step)
    return rng.sample(eligible, min(limit, len(eligible))), len(top), len(eligible)


def reference_trace(model, tokenizer, prompt_ids, generation):
    inputs = torch.tensor([prompt_ids], device=model.device)
    result = model.generate(
        input_ids=inputs, attention_mask=torch.ones_like(inputs),
        generation_config=generation, use_model_defaults=False,
    )
    reference, reason, eos = stopped_row(
        result.sequences[0, inputs.shape[1]:].tolist(), generation.eos_token_id,
        generation.max_new_tokens,
    )
    ids = reference if eos is None else reference[:-1]
    text = tokenizer.decode(ids, clean_up_tokenization_spaces=False)
    parsed = parse_answer(text)
    length = 0 if parsed["boundary"] is None else reasoning_length(tokenizer, ids, text, parsed["boundary"])
    if len(result.logits) != len(reference):
        raise RuntimeError("The reference logits and generated tokens have different lengths")
    mismatches = []
    steps = []
    for index, raw in enumerate(result.logits):
        logits = raw[0].float()
        best = logits.argmax().item()
        if best != reference[index]:
            mismatches.append({"position": index + 1, "generated": reference[index], "argmax": best,
                               "logit_gap": (logits[best] - logits[reference[index]]).item()})
        if index >= length:
            continue
        log_p = logits.log_softmax(dim=-1)
        probs = log_p.exp()
        entropy = -torch.special.xlogy(probs, probs).sum().item()
        # Stable sorting gives the lower ID first for equal logits, as in argmax.
        top_ids = logits.argsort(descending=True, stable=True)[:3].tolist()
        candidates = [
            {"rank": rank, "id": token, "text": tokenizer.decode([token], clean_up_tokenization_spaces=False),
             "probability": probs[token].item()}
            for rank, token in zip("ABC", top_ids)
        ]
        steps.append({"position": index + 1, "entropy": entropy, "candidates": candidates})
    return {
        "reference_ids": reference, "text": text, "reasoning_length": length, **parsed,
        "stop_reason": reason, "first_eos_id": eos, "argmax_mismatches": mismatches,
        "positions_checked": len(reference),
    }, steps


def token_category(text):
    text = text.strip()
    if text.isalpha():
        return "word"
    if re.fullmatch(NUMBER, text):
        return "number"
    if text in {"+", "-", "−", "*", "×", "/", "÷", "=", r"\times", r"\div"}:
        return "operator"
    return "format_other"


class TraceGenerator:
    def __init__(self, config, prepared, *, prepared_instruction=None, split="train"):
        manifest_bytes = (prepared / "splits.json").read_bytes()
        self.manifest = json.loads(manifest_bytes)
        env = json.loads((prepared / "environment.json").read_text())
        self.sha = hashlib.sha256(manifest_bytes).hexdigest()
        if self.sha != env["splits_sha256"] or env["model"] != config["model"] or env["dataset"] != config["dataset"]:
            raise ValueError("The manifest or snapshots differ from the preparation job")
        self.config = config
        self.prepared_instruction = prepared_instruction or config["prompt_instruction"]
        self.first_prompt_ids = env["smoke_test"]["input_ids"]
        dataset = config["dataset"]
        self.split = split
        path = Path(dataset["snapshot_path"]) / dataset["data_files"][split]
        self.data = load_dataset("parquet", data_files={split: str(path)}, split=split)
        if len(self.data) != self.manifest["split_sizes"][split]:
            raise ValueError(f"Unexpected number of rows in the cached {split} split")
        snapshot = config["model"]["snapshot_path"]
        self.tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            snapshot, local_files_only=True, dtype=torch.bfloat16
        ).eval().to("cuda")
        self.allowed = set(self.tokenizer.get_vocab().values()) - set(self.tokenizer.all_special_ids)
        common = dict(config["decoding"]["common"], bos_token_id=self.model.generation_config.bos_token_id)
        self.greedy = GenerationConfig(**common, **config["decoding"]["reference"])
        self.sampling = GenerationConfig(**common, **config["decoding"]["rollout"])

    @torch.inference_mode()
    def trace_question(self, order, *, stage, limit):
        phase = "formal" if self.split == "test" else "pilot"
        if not 1 <= order <= len(self.manifest[phase]):
            raise ValueError("Requested question order is outside the manifest")
        row = self.manifest[phase][order - 1]
        if row["split"] != self.split or row["order"] != order:
            raise ValueError(f"Unexpected {phase} split or order in the manifest")
        example = self.data[row["row_index"]]
        gold = parse_answer(example["answer"])["answer"]
        if gold is None:
            raise ValueError("Could not parse the GSM8K gold number")
        instruction = self.config["prompt_instruction"]
        prompt, ids = render_question(self.tokenizer, example["question"], instruction)
        if order == 1:
            original_ids = ids
            if instruction != self.prepared_instruction:
                _, original_ids = render_question(self.tokenizer, example["question"], self.prepared_instruction)
            if self.split == "train" and original_ids != self.first_prompt_ids:
                raise ValueError("Original prompt IDs differ from the CPU preparation job")
            if self.tokenizer.encode(prompt, add_special_tokens=False) != ids:
                raise ValueError("Rendered experimental prompt does not reproduce the model input IDs")
        reference, steps = reference_trace(self.model, self.tokenizer, ids, self.greedy)
        settings = self.config["sampling"]
        rng = random.Random(f"{settings['seed']}:{self.split}:{row['row_index']}:{stage}-site")
        sites, n_high, n_eligible = select_sites(
            steps, self.allowed, settings["high_entropy_fraction"], settings["min_candidate_probability"],
            rng, limit,
        )
        for site in sites:
            self.describe_site(site, ids, reference)
        status = "selected" if sites else "no_eligible_site"
        if reference["boundary"] is None:
            status = "missing_answer_boundary"
        return {
            f"{phase}_question": row, "question": example["question"], "gold": gold, "status": status,
            "prompt": prompt, "input_ids": ids, "reference": reference,
            "n_high_entropy": n_high, "n_eligible": n_eligible, "sites": sites,
        }

    def describe_site(self, site, ids, reference):
        prefix = ids + reference["reference_ids"][:site["position"] - 1]
        tensor = torch.tensor([prefix], device=self.model.device)
        replay = self.model(tensor, logits_to_keep=1, use_cache=False).logits[0, -1].float()
        a, b, c = site["candidates"]
        for candidate in site["candidates"]:
            candidate["category"] = token_category(candidate["text"])
        vectors = self.model.get_input_embeddings().weight
        site.update({
            "prefix_ids": prefix, "replay_argmax": replay.argmax().item(),
            "replay_logit_gap_ab": (replay[a["id"]] - replay[b["id"]]).item(),
            "relative_position": site["position"] / reference["reasoning_length"],
            "probability_mass": a["probability"] + b["probability"],
            "log_probability_ratio": math.log(b["probability"] / a["probability"]),
            "distance_ab": 1 - F.cosine_similarity(vectors[a["id"]].float(), vectors[b["id"]].float(), dim=0).item(),
            "pair_category": a["category"] if a["category"] == b["category"] else "mixed",
            "c_eligible": c["id"] in self.allowed and c["probability"] >= self.config["sampling"]["min_candidate_probability"],
        })
        if self.config.get("use_d_ctx", False):
            site["distance_ctx_ab"] = context_distance_ab(self.model, site)
        if self.split == "test" and site["c_eligible"]:
            site["distance_ac"] = 1 - F.cosine_similarity(vectors[a["id"]].float(), vectors[c["id"]].float(), dim=0).item()

    @torch.inference_mode()
    def rollouts(self, trace, site, group="AB"):
        settings = self.config["sampling"]
        formal = self.split == "test"
        question = trace["formal_question"] if formal else trace["pilot_question"]
        repeats = self.config["formal"]["repeats_per_branch"] if formal else settings["pilot_rollouts_per_branch"]
        return sample_group(
            self.model, self.tokenizer, trace["input_ids"], trace["reference"]["reference_ids"],
            site, self.sampling, repeats, settings["seed"], self.split, question["row_index"],
            trace["gold"], group=group,
        )


def run_smoke(config, prepared, order):
    generator = TraceGenerator(config, prepared)
    report = generator.trace_question(order, stage="smoke", limit=1)
    sites = report.pop("sites")
    site = sites[0] if sites else None
    report.update({
        "site": site, "rollouts": generator.rollouts(report, site) if site else [],
        "splits_sha256": generator.sha, "snapshot": config["model"],
        "tokenizer_revision": config["model"]["revision"],
        "gpu": torch.cuda.get_device_name(), "dtype": str(generator.model.dtype),
        "generation": {"reference": generator.greedy.to_dict(), "rollout": generator.sampling.to_dict()},
    })
    if site:
        report["status"] = "sampled"
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", required=True, type=Path)
    parser.add_argument("--pilot-order", type=int, default=1)
    args = parser.parse_args()
    config = yaml.safe_load(Path("study.yaml").read_text())
    report = run_smoke(config, args.prepared, args.pilot_order)
    output = Path(os.environ["RUN_DIR"]) / "smoke.json"
    temporary = output.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temporary.replace(output)
    trace = report["reference"]
    print(f"Pilot row {report['pilot_question']['row_index']} on {report['gpu']}: {report['status']}")
    print(f"Greedy argmax mismatches: {len(trace['argmax_mismatches'])}/{trace['positions_checked']}")
    print(f"Reasoning tokens: {trace['reasoning_length']}, eligible sites: {report['n_eligible']}")
    if report["site"]:
        site = report["site"]
        print(f"Position {site['position']}: A={site['candidates'][0]['id']}, replay argmax={site['replay_argmax']}")
        print("A/B row counts:", dict(Counter(r["candidate"] for r in report["rollouts"])))
        print("Stop reasons:", dict(Counter(r["stop_reason"] for r in report["rollouts"])))
        print("Valid numeric rows:", sum(r["valid"] for r in report["rollouts"]), "/", len(report["rollouts"]))
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
