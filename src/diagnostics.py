"""Refit after excluding explicit answer restatements and check influence under shuffled branch labels."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re

import numpy as np
from transformers import AutoTokenizer

from src.analysis import fork_influence, load_score_table, publish_summary
from src.answers import NUMBER, normalize_number
from src.pilot import save_json
from src.score import INVALID, primary_effect, site_counts, site_key


# Match an explicit cue and a single numeric answer through the end of its line.
# Requiring the entire tail to match keeps ordinary final equations in the analysis.
RESTATEMENT = re.compile(
    r"(?:^|(?<=[.?!;,]))[ \t]*(?P<statement>(?:\*{1,2})?\b"
    r"(?:(?:so|thus|hence|therefore)[ \t]*,?[ \t]+)?(?:(?:the|my|our)[ \t]+)?"
    r"(?:final[ \t]+)?answer(?:[ \t]+(?:is|equals)\b[ \t]*:?[ \t]*|[ \t]*:[ \t]*)"
    r"(?:[ \t*$£€]|\\[$(\[]|\\boxed[ \t]*\{)*"
    rf"(?P<number>{NUMBER})"
    r"(?:[}*$%]|\\[%\])])*"
    r"(?:[ \t]+[a-z]+(?:[ \t]+per[ \t]+[a-z]+)?)?"
    r"[.!]?(?:\*{1,2})?)(?=[ \t]*\r?$)", re.I | re.M,
)


def restatement_spans(reference):
    text = reference["text"]
    boundary = reference["boundary"]
    if boundary is None or not 0 <= boundary <= len(text):
        raise ValueError("Selected reference needs a valid final-answer boundary")
    spans = []
    for match in RESTATEMENT.finditer(text[:boundary]):
        try:
            normalize_number(match["number"])
        except ZeroDivisionError:
            continue
        spans.append(match.span("statement"))
    return spans


def locate_restatements(trace, tokenizer):
    """Return matched text and overlapping 1-based positions on the original generated IDs."""
    positions = trace["sites"]
    if not positions:
        return []
    ref = trace["reference"]
    text = ref["text"]
    ids = ref["reference_ids"]
    if ref["first_eos_id"] is not None:
        if ids[-1] != ref["first_eos_id"]:
            raise ValueError("Reference EOS differs from its final token")
        ids = ids[:-1]

    def decode(tokens):
        return tokenizer.decode(tokens, clean_up_tokenization_spaces=False)

    if decode(ids) != text or any(not 1 <= pos <= ref["reasoning_length"] for pos in positions):
        raise ValueError("Reference text or selected position does not match the saved token sequence")
    matches = [{"start": lo, "end": hi, "text": text[lo:hi], "positions": []}
               for lo, hi in restatement_spans(ref)]
    if matches:
        for pos in positions:
            # Each side can end inside a UTF-8 character. Only count characters
            # that agree with the full decode from that side.
            left = os.path.commonprefix((text, decode(ids[:pos-1])))
            right = os.path.commonprefix((text[::-1], decode(ids[pos:])[::-1]))
            start, end = len(left), len(text) - len(right)
            for match in matches:
                if start < match["end"] and match["start"] < end:
                    match["positions"].append(pos)
    return matches


def null_distribution(values):
    if not len(values):
        return None
    return {"mean": float(np.mean(values)), "sd": float(np.std(values)),
            "p025_p975": np.quantile(values, [.025, .975]).tolist()}


def shuffle_influences(a, b, seed, key, draws):
    """Shuffle the pooled valid answers within a site, preserving both branch sizes."""
    if min(len(a), len(b)) < 2:
        return None
    rng = np.random.default_rng([seed, *key])
    pooled = np.array([*a, *b], dtype=object)
    result = np.empty(draws)
    for i in range(draws):
        shuffled = rng.permutation(pooled)
        result[i] = fork_influence(shuffled[:len(a)], shuffled[len(a):])
    return result


def run(score_dir, output_dir):
    summary, rows, digest = load_score_table(score_dir, None)
    formal = Path(summary["formal_directory"])
    protocol = json.loads((formal / "formal_protocol.json").read_text())
    config = protocol["config"]
    seed = summary["primary"]["seed"]
    if protocol["splits_sha256"] != summary["splits_sha256"] or config["sampling"]["seed"] != seed:
        raise ValueError("Score table and formal protocol disagree on the manifest or seed")
    model = config["model"]
    tokenizer = AutoTokenizer.from_pretrained(model["snapshot_path"], local_files_only=True)
    raw_traces = (formal / "traces.jsonl").read_bytes()
    seen_questions, selected, excluded = set(), set(), set()
    matches = []
    for line in raw_traces.splitlines():
        trace = json.loads(line)
        question = trace["formal_question"]
        q = question["row_index"]
        if q in seen_questions or question["split"] != "test" or len(set(trace["sites"])) != len(trace["sites"]):
            raise ValueError(f"Unexpected or duplicate reference record at {q}")
        seen_questions.add(q)
        selected.update((q, pos) for pos in trace["sites"])
        for match in locate_restatements(trace, tokenizer):
            matches.append(dict(row_index=q, **match))
            excluded.update((q, pos) for pos in match["positions"])
    if (len(seen_questions) != summary["preselected_questions"] or len(rows) != len(selected)
            or selected != {site_key(r) for r in rows}):
        raise ValueError("Scored sites and reference sample differ")
    usable = [r for r in rows if r["ab_usable"]]
    coverage = {"ab_selected": site_counts(rows), "ab_usable": site_counts(usable)}
    if any(counts != summary["coverage"][key] for key, counts in coverage.items()):
        raise ValueError("A/B sample differs from the score summary")

    draws = 500
    all_draws, primary_draws, estimable, site_details = [], [], [], []
    settings = config["formal"]
    for row in sorted(rows, key=site_key):
        key = site_key(row)
        valid = []
        for rank in ("A", "B"):
            answers = row[f"answers_{rank}"]
            if len(answers) != settings["repeats_per_branch"] or None in answers:
                raise ValueError(f"Incomplete {rank} repeats at {key}")
            branch = [answer for answer in answers if answer != INVALID]
            if len(branch) != row[f"n_valid_{rank}"]:
                raise ValueError(f"Valid {rank} count differs at {key}")
            valid.append(branch)
        a, b = valid
        is_usable = min(len(a), len(b)) >= settings["min_valid_per_branch"]
        if is_usable != row["ab_usable"] or (is_usable and not math.isclose(
                fork_influence(a, b), row["I_ab"], rel_tol=0., abs_tol=1e-12)):
            raise ValueError(f"Valid-answer scoring differs at {key}")
        values = shuffle_influences(a, b, seed, key, draws)
        if values is not None:
            estimable.append(row)
            all_draws.append(values)
            if is_usable:
                primary_draws.append(values)
        site_details.append(dict(row_index=key[0], position=key[1], ab_usable=is_usable,
                                 restatement=key in excluded, n_A=len(a), n_B=len(b),
                                 permutation=null_distribution(values) if values is not None else None))

    retained = [r for r in usable if site_key(r) not in excluded]
    refit = primary_effect(retained, seed, summary["primary"]["bootstrap_requested"])
    result = {
        "formal_directory": str(formal), "score_directory": str(score_dir.resolve()),
        "site_scores_sha256": digest, "traces_sha256": hashlib.sha256(raw_traces).hexdigest(),
        "splits_sha256": summary["splits_sha256"], "tokenizer_revision": model["revision"], "coverage": coverage,
        "primary": summary["primary"], "restatement": {
            "matched_spans": len(matches), "matched_questions": len({m["row_index"] for m in matches}),
            "excluded_selected": site_counts([r for r in rows if site_key(r) in excluded]),
            "excluded_usable": site_counts([r for r in usable if site_key(r) in excluded]),
            "retained_fit": refit,
        },
        "permutation": {
            "seed": seed, "draws_per_estimable_site": draws, "estimable": site_counts(estimable),
            "all_estimable_site_draws": null_distribution(all_draws),
            "primary_site_draws": null_distribution(primary_draws),
        },
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    save_json(output_dir / "diagnostic_sites.json", {"restatement_matches": matches, "sites": site_details})
    return publish_summary(result, output_dir, "diagnostic_summary.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score-dir", type=Path, required=True)
    args = parser.parse_args()
    run(args.score_dir, Path(os.environ["RUN_DIR"]))
