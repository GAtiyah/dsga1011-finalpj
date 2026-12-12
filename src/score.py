"""Audit formal forks and estimate the primary and sensitivity regressions."""

import argparse
from collections import Counter
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import median

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from src.analysis import (adjusted_controls, adjusted_distance_slope, fork_influence,
                          load_score_table, publish_summary)
from src.annotation import LABELS
from src.answers import parse_answer
from src.formal import farther_candidate
from src.pilot import save_json
from src.rollouts import stopped_row


INVALID = "INVALID"
PAIR_CATEGORIES = ("word", "number", "operator", "format_other", "mixed")
ORIGINAL_RUBRIC_SHA256 = "14ee77b0fe29ab647ba12fdbf8ec5ab2ef1888a8a2018037577730372f67a081"


def read_jsonl(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def site_key(record):
    if record["split"] != "test":
        raise ValueError("Expected a formal test site")
    return record["row_index"], record["position"]


def site_counts(rows):
    return {"questions": len({r["row_index"] for r in rows}), "sites": len(rows)}


def index_by_id(items):
    result = {item["blind_id"]: item for item in items}
    if len(result) != len(items):
        raise ValueError("Duplicate blind ID")
    return result


def compatible_rubrics(public, annotated):
    if public == annotated:
        return True
    # Allow the English labels with the exact rubric from the original blind sheet.
    digest = hashlib.sha256(json.dumps(public, sort_keys=True).encode()).hexdigest()
    return annotated == LABELS and digest == ORIGINAL_RUBRIC_SHA256


def join_annotations(directory, annotated, sites, traces, digest, expected_count):
    path = directory / "annotation_first"
    key = json.loads((path / "private_key.json").read_text())
    if key["splits_sha256"] != digest:
        raise ValueError("Private key belongs to a different manifest")
    public = json.loads((path / "sheet.json").read_text())
    originals, labels, keys = (index_by_id(doc["items"]) for doc in (public, annotated, key))
    if (originals.keys() != labels.keys() or originals.keys() != keys.keys()
            or len(originals) != expected_count or not compatible_rubrics(public["labels"], annotated["labels"])):
        raise ValueError("AI annotations do not match the formal blind sheet")
    result, questions = {}, set()
    for blind_id, item in labels.items():
        record = keys[blind_id]
        loc = site_key(record)
        row, _ = loc
        if row in questions or loc not in sites:
            raise ValueError(f"Duplicate question or unknown annotation site for {blind_id}")
        questions.add(row)
        if (dict(item, label="") != dict(originals[blind_id], label="")
                or item["label"] not in annotated["labels"] or item["question"] != traces[row]["question"]):
            raise ValueError(f"Changed public fields or invalid label for {blind_id}")
        candidates = {c["rank"]: c for c in sites[loc]["candidates"]}
        order = record["display_order"]
        if (sorted(order) != ["A", "B"] or record["token_ids"] != [candidates[r]["id"] for r in order]
                or [item["candidate_1"], item["candidate_2"]] != [candidates[r]["text"] for r in order]):
            raise ValueError(f"Inconsistent candidate mapping for {blind_id}")
        result[loc] = (blind_id, item["label"])
    return result


def reconstruct_rollouts(path, sites, traces, repeats, decoding):
    # None identifies a missing record. INVALID is an observed, unscorable rollout.
    groups = {key: {c["rank"]: [None] * repeats for c in site["candidates"]
                    if c["rank"] in "AB" or site["c_eligible"]} for key, site in sites.items()}
    stops, sources = Counter(), Counter()
    conflicts = 0
    for row in read_jsonl(path):
        key = site_key(row)
        rank, repeat = row["candidate"], row["repeat"]
        if key not in groups or rank not in groups[key] or not 1 <= repeat <= repeats:
            raise ValueError(f"Unexpected rollout at {key}, {rank}, repeat {repeat}")
        samples = groups[key][rank]
        if samples[repeat - 1] is not None:
            raise ValueError(f"Duplicate rollout at {key}, {rank}, repeat {repeat}")
        candidate = sites[key]["candidates"]["ABC".index(rank)]
        group = "C" if rank == "C" else "AB"
        batch_row = repeat - 1 + (repeats if rank == "B" else 0)
        if (row["candidate_id"], row["batch_group"], row["batch_row"]) != (candidate["id"], group, batch_row):
            raise ValueError(f"Forced candidate or batch order differs at {key}, {rank}, repeat {repeat}")

        ids, stop, eos = stopped_row(row["new_ids"], decoding["eos_token_id"], decoding["max_new_tokens"])
        parsed = parse_answer(row["text"])
        valid = stop == "eos" and parsed["answer"] is not None
        correct = valid and parsed["answer"] == traces[key[0]]["gold"]
        if (ids != row["new_ids"] or len(ids) != row["effective_length"]
                or (stop, eos, valid, correct) != (row["stop_reason"], row["first_eos_id"], row["valid"], row["correct"])
                or any(row[k] != v for k, v in parsed.items())):
            raise ValueError(f"Scoring or stop record differs at {key}, {rank}, repeat {repeat}")
        samples[repeat - 1] = parsed["answer"] if valid else INVALID
        stops[stop] += 1
        sources[parsed["source"] or "missing"] += 1
        conflicts += parsed["conflict"]
    for key, branches in groups.items():
        if any(None in samples for samples in branches.values()):
            raise ValueError(f"Missing rollout repeats at {key}")
    return groups, dict(stops), dict(sources), conflicts


def score_site(site, branches, trace, settings):
    candidates = site["candidates"]
    position = site["position"]
    ref = trace["reference"]
    if (trace["formal_question"]["fold"] != site["fold"] or not 1 <= position <= ref["reasoning_length"]
            or site["prefix_ids"] != trace["input_ids"] + ref["reference_ids"][:position - 1]):
        raise ValueError(f"Invalid reference prefix or fold at {site_key(site)}")
    far = None
    if site["c_eligible"]:
        far = farther_candidate(site["distance_ab"], site["distance_ac"], settings["distance_tie_tolerance"])
    if far != site["farther_candidate"]:
        raise ValueError(f"Near/far assignment differs at {site_key(site)}")

    table_row = {k: v for k, v in site.items() if k != "prefix_ids"}
    valid = {r: [v for v in values if v != INVALID] for r, values in branches.items()}
    ab = min(len(valid["A"]), len(valid["B"])) >= settings["min_valid_per_branch"]
    abc = ab and site["c_eligible"] and len(valid["C"]) >= settings["min_valid_per_branch"]
    i_ab = fork_influence(valid["A"], valid["B"]) if ab else None
    i_ac = fork_influence(valid["A"], valid["C"]) if abc else None
    delta = None
    if abc and far != "tie":
        delta = i_ab - i_ac if far == "B" else i_ac - i_ab
    table_row.update(
        gold=trace["gold"], reference_answer_matches_gold=ref["answer"] == trace["gold"],
        reference_stop_reason=ref["stop_reason"],
        ab_usable=ab, abc_usable=abc, I_ab=i_ab, I_ac=i_ac, delta_prefix=delta,
        I_ab_invalid=fork_influence(branches["A"], branches["B"]),
        replay_mismatch=site["replay_argmax"] != candidates[0]["id"],
    )
    for rank in "ABC":
        values = branches.get(rank)
        table_row[f"answers_{rank}"] = values
        table_row[f"n_valid_{rank}"] = len(valid[rank]) if values is not None else None
        table_row[f"accuracy_{rank}"] = values.count(trace["gold"]) / len(values) if values is not None else None
    return table_row


def replay_detail(row):
    a, b, _ = row["candidates"]
    winner = row["replay_argmax"]
    return {
        "row_index": row["row_index"], "position": row["position"],
        "candidates": row["candidates"], "replay_argmax_id": winner,
        "replay_winner_original_rank": next((c["rank"] for c in row["candidates"] if c["id"] == winner), "outside_top3"),
        "reference_logit_gap_ab_from_probabilities": math.log(a["probability"] / b["probability"]),
        "replay_logit_gap_ab": row["replay_logit_gap_ab"],
        "ab_usable": row["ab_usable"], "abc_usable": row["abc_usable"],
    }


def primary_effect(rows, seed, replicates=2000):
    sample = [r for r in rows if r["ab_usable"]]
    return distance_effect(sample, "distance_ab", "I_ab", seed, replicates)


def distance_effect(sample, distance_field, outcome_field, seed, replicates, *, adjust_pair_category=False):
    """Fit the adjusted slope per question-weighted SD and refit it on whole-question draws."""
    questions, group, sizes = np.unique([r["row_index"] for r in sample], return_inverse=True, return_counts=True)
    n = len(questions)
    report = {"questions": n, "sites": len(sample), "beta_D": None, "ci95": None,
              "bootstrap_requested": replicates, "bootstrap_identified": 0, "seed": seed}
    if not sample:
        return dict(report, reason="No sites in regression sample")
    controls = adjusted_controls(sample)
    if adjust_pair_category:
        categories = np.array([r["pair_category"] for r in sample])
        # The intercept absorbs the first observed category.
        indicators = categories[:, None] == np.unique(categories)[1:]
        controls = np.column_stack((controls, indicators))
    distance = np.array([r.get(distance_field) for r in sample], dtype=float)
    y = np.array([r.get(outcome_field) for r in sample], dtype=float)
    if not all(np.isfinite(arr).all() for arr in (controls, distance, y)):
        raise ValueError(f"Missing or non-finite regression data for {distance_field} and {outcome_field}")

    def fit(multiplicity):
        weights = multiplicity[group] / sizes[group]
        use = weights > 0
        w, d = weights[use], distance[use]
        if d.max() == d.min():
            return None
        centered = d - np.average(d, weights=w)
        sd = np.sqrt(np.average(centered**2, weights=w))
        return adjusted_distance_slope(controls[use], centered / sd, y[use], w)

    report["beta_D"] = fit(np.ones(n, dtype=int))
    if report["beta_D"] is None:
        return dict(report, reason="Distance has no identifiable variation after adjustment")
    rng = np.random.default_rng(seed)
    estimates = []
    for _ in range(replicates):
        multiplicity = np.bincount(rng.integers(n, size=n), minlength=n)
        beta = fit(multiplicity)
        if beta is not None:
            estimates.append(beta)
    report["bootstrap_identified"] = len(estimates)
    if len(estimates) >= 2:
        report["ci95"] = np.quantile(estimates, [.025, .975]).tolist()
    return report


def run_sensitivity(score_dir, output_dir):
    summary, rows, digest = load_score_table(score_dir, None)
    protocol = json.loads((Path(summary["formal_directory"]) / "formal_protocol.json").read_text())
    config = protocol["config"]
    seed = config["sampling"]["seed"]
    primary = summary["primary"]
    if protocol["splits_sha256"] != summary["splits_sha256"] or seed != primary["seed"]:
        raise ValueError("Score summary and formal protocol disagree on the manifest or seed")
    repeats = config["formal"]["repeats_per_branch"]
    seen = set()
    for row in rows:
        key = site_key(row)
        if key in seen:
            raise ValueError(f"Duplicate scored site at {key}")
        seen.add(key)
        a, b = row["answers_A"], row["answers_B"]
        if any(branch is None or len(branch) != repeats or None in branch for branch in (a, b)):
            raise ValueError(f"Missing A/B repeat at {key}")
        if not math.isclose(fork_influence(a, b), row["I_ab_invalid"], abs_tol=1e-12):
            raise ValueError(f"All-repeat influence differs from the score table at {key}")

    usable = [r for r in rows if r["ab_usable"]]
    for name, sample in (("ab_selected", rows), ("ab_usable", usable)):
        counts = site_counts(sample)
        if counts != summary["coverage"][name]:
            raise ValueError(f"Scored sample differs from the score summary for {name}")

    replicates = primary["bootstrap_requested"]
    use_d_ctx = config.get("use_d_ctx", False)
    if use_d_ctx:
        context = distance_effect(usable, "distance_ctx_ab", "I_ab", seed, replicates)
    else:
        context = {"reason": "Contextual distance disabled in the formal protocol"}
    result = {
        "score_directory": str(score_dir.resolve()), "formal_directory": summary["formal_directory"],
        "splits_sha256": summary["splits_sha256"], "site_scores_sha256": digest,
        "repeats_per_branch": repeats, "use_d_ctx": use_d_ctx,
        "primary": primary,
        "invalid_all_sites": distance_effect(rows, "distance_ab", "I_ab_invalid", seed, replicates),
        "layer14_context": context,
    }
    return publish_summary(result, output_dir, "sensitivity_summary.json")


def quartiles(values):
    return np.quantile(values, [.25, .5, .75]).tolist() if len(values) else None


def describe_pair_category(selected):
    usable = [r for r in selected if r["ab_usable"]]
    d = np.array([r["distance_ab"] for r in usable])
    influence = np.array([r["I_ab"] for r in usable])
    counts = site_counts(usable)
    correlation = None
    if counts["questions"] >= 2 and np.ptp(d) > 0 and np.ptp(influence) > 0:
        per_question = Counter(r["row_index"] for r in usable)
        weights = [1 / per_question[r["row_index"]] for r in usable]
        covariance = np.cov(d, influence, aweights=weights, ddof=0)
        correlation = float(covariance[0, 1] / np.sqrt(covariance[0, 0] * covariance[1, 1]))
    return {
        "selected": site_counts(selected), "usable": counts,
        "D_selected_quartiles": quartiles([r["distance_ab"] for r in selected]),
        "D_usable_quartiles": quartiles(d), "I_usable_quartiles": quartiles(influence),
        "question_weighted_pearson_D_I": correlation,
    }


def run_pair_categories(score_dir, output_dir):
    fields = ["split", "row_index", "position", "pair_category", "distance_ab", "I_ab", "ab_usable",
              "entropy", "relative_position", "probability_mass", "log_probability_ratio"]
    summary, rows, digest = load_score_table(score_dir, fields)
    groups = {name: [] for name in PAIR_CATEGORIES}
    seen = set()
    for row in rows:
        key = site_key(row)
        if key in seen or row["pair_category"] not in groups:
            raise ValueError(f"Duplicate site or unknown A/B pair category at {key}")
        seen.add(key)
        values = (row["distance_ab"], row["I_ab"]) if row["ab_usable"] else (row["distance_ab"],)
        if any(value is None or not math.isfinite(value) for value in values):
            raise ValueError(f"Missing or non-finite category analysis data at {key}")
        groups[row["pair_category"]].append(row)
    usable = [r for r in rows if r["ab_usable"]]
    coverage = {"ab_selected": site_counts(rows), "ab_usable": site_counts(usable)}
    if any(counts != summary["coverage"][name] for name, counts in coverage.items()):
        raise ValueError("A/B sample differs from the completed score summary")
    primary = summary["primary"]
    adjusted = distance_effect(usable, "distance_ab", "I_ab", primary["seed"],
                               primary["bootstrap_requested"], adjust_pair_category=True)
    result = {
        "score_directory": str(score_dir.resolve()), "formal_directory": summary["formal_directory"],
        "splits_sha256": summary["splits_sha256"], "site_scores_sha256": digest, "coverage": coverage,
        "categories": {name: describe_pair_category(sample) for name, sample in groups.items()},
        "primary": primary, "category_adjusted": adjusted,
    }
    return publish_summary(result, output_dir, "pair_category_summary.json")


def summarize_labels(rows, names):
    result = {}
    for name in names:
        sub = [r for r in rows if r["ai_label"] == name]
        usable = [r for r in sub if r["ab_usable"]]
        result[name] = {
            "annotated": len(sub), "ab_usable": len(usable),
            "median_D_all_labeled": median(r["distance_ab"] for r in sub) if sub else None,
            "median_D_ab_usable": median(r["distance_ab"] for r in usable) if usable else None,
            "median_I_ab_usable": median(r["I_ab"] for r in usable) if usable else None,
        }
    return result


def run(directory, ai_sheet, output):
    header = json.loads((directory / "formal_summary.json").read_text())
    protocol = json.loads((directory / "formal_protocol.json").read_text())
    config, digest = protocol["config"], protocol["splits_sha256"]
    settings = config["formal"]
    if header["status"] != "complete" or digest != settings["manifest_sha256"]:
        raise ValueError("Expected a complete formal run with the locked manifest")
    parser_hash = hashlib.sha256(Path(__file__).with_name("answers.py").read_bytes()).hexdigest()
    if parser_hash != protocol["code_sha256"]["answers.py"]:
        raise ValueError("Use the answer parser from the original sampling run")
    traces = {}
    for trace in read_jsonl(directory / "traces.jsonl"):
        loc = trace["formal_question"]
        if loc["split"] != "test" or loc["row_index"] in traces or len(set(trace["sites"])) != len(trace["sites"]):
            raise ValueError("Duplicate formal trace or selected position, or incorrect split")
        traces[loc["row_index"]] = trace
    design = pq.read_table(directory / "sites.parquet").to_pylist()
    sites = {site_key(record): record for record in design}
    if (len(sites) != len(design) or set(sites) != {(q, p) for q, t in traces.items() for p in t["sites"]}):
        raise ValueError("Selected sites do not match the reference traces")
    for site in design:
        cs = site["candidates"]
        if [c["rank"] for c in cs] != list("ABC") or len({c["id"] for c in cs}) != 3:
            raise ValueError(f"Invalid original candidate ranks or IDs at {site_key(site)}")

    expected_labels = min(settings["blind_questions"], len({q for q, _ in sites}))
    if len(traces) != config["sampling"]["formal_questions"] or header["blind_items"] != expected_labels:
        raise ValueError("Formal question count or blind sample size differs from the design")
    ai_bytes = ai_sheet.read_bytes()
    annotated = json.loads(ai_bytes)
    labels = join_annotations(directory, annotated, sites, traces, digest, expected_labels)
    groups, stops, sources, conflicts = reconstruct_rollouts(
        directory / "rollouts.jsonl", sites, traces, settings["repeats_per_branch"], protocol["generation"]["rollout"])
    rows = []
    for key, site in sites.items():
        row = score_site(site, groups[key], traces[key[0]], settings)
        row["blind_id"], row["ai_label"] = labels.get(key, (None, None))
        rows.append(row)

    subsets = {"ab_selected": rows, "ab_usable": [r for r in rows if r["ab_usable"]],
               "c_eligible": [r for r in rows if r["c_eligible"]], "abc_usable": [r for r in rows if r["abc_usable"]],
               "abc_usable_without_ties": [r for r in rows if r["delta_prefix"] is not None]}
    mismatches = [replay_detail(r) for r in rows if r["replay_mismatch"]]
    counts = {
        "preselected_questions": len(traces), "reference_status": dict(Counter(t["status"] for t in traces.values())),
        "reference_argmax_mismatches": sum(len(t["reference"]["argmax_mismatches"]) for t in traces.values()),
        "coverage": {k: {"questions": len({r["row_index"] for r in sub}), "sites": len(sub)} for k, sub in subsets.items()},
        "rollouts_by_branch": {rank: sum(len(r[f"answers_{rank}"] or []) for r in rows) for rank in "ABC"},
        "valid_by_branch": {rank: sum(r[f"n_valid_{rank}"] or 0 for r in rows) for rank in "ABC"},
        "stop_reasons": stops, "replay_mismatches": len(mismatches),
    }
    for key, value in counts.items():
        if value != header[key]:
            raise ValueError(f"Reconstructed {key} differs from formal_summary.json: {value} vs {header[key]}")
    seed = config["sampling"]["seed"]
    report = {
        "formal_directory": str(directory.resolve()), "splits_sha256": digest, "sampling_gpu": protocol["gpu"],
        "ai_sheet_sha256": hashlib.sha256(ai_bytes).hexdigest(), "annotator": "Codex (AI)",
        "numpy_version": np.__version__,
        "analysis_sha256": {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                            for name in ("analysis.py", "score.py")},
        **counts, "answer_sources_all_rollouts": sources, "conflicting_markers": conflicts,
        "replay_details": mismatches,
        "ai_label_summary": summarize_labels(rows, annotated["labels"]),
        "primary": primary_effect(rows, seed),
    }
    if output.resolve() == directory.resolve():
        raise ValueError("Use a separate scoring output directory")
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".score.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        tmp = output / "site_scores.parquet.tmp"
        pq.write_table(pa.Table.from_pylist(rows), tmp)
        # A requeued job must never expose an old completion marker alongside a new table.
        summary_file = output / "score_summary.json"
        summary_file.unlink(missing_ok=True)
        tmp.replace(output / "site_scores.parquet")
        save_json(summary_file, report)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--formal-dir", type=Path)
    inputs.add_argument("--score-dir", type=Path, help="Completed score directory for sensitivity analyses")
    inputs.add_argument("--pair-category-dir", type=Path, help="Completed score directory for token-pair analysis")
    parser.add_argument("--annotations", "--ai-sheet", dest="ai_sheet", type=Path)
    args = parser.parse_args()
    if (args.formal_dir is not None) != (args.ai_sheet is not None):
        parser.error("--formal-dir and --annotations must be supplied together")
    if args.pair_category_dir is not None:
        run_pair_categories(args.pair_category_dir, Path(os.environ["RUN_DIR"]))
    elif args.score_dir is not None:
        run_sensitivity(args.score_dir, Path(os.environ["RUN_DIR"]))
    else:
        run(args.formal_dir, args.ai_sheet, Path(os.environ["RUN_DIR"]))
