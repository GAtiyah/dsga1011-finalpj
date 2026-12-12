"""Analyze pilot repeatability, paired alternatives, and within-question distance effects."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml


def fork_influence(a, b):
    """Unbiased cross-branch disagreement minus mean within-branch disagreement."""
    if min(len(a), len(b)) < 2:
        raise ValueError("Each branch needs at least two valid answers")
    ca, cb = Counter(a), Counter(b)
    cross_match = sum(n * cb[k] for k, n in ca.items()) / (len(a) * len(b))
    within_a = sum(n * (n - 1) for n in ca.values()) / (len(a) * (len(a) - 1))
    within_b = sum(n * (n - 1) for n in cb.values()) / (len(b) * (len(b) - 1))
    return (within_a + within_b) / 2 - cross_match


def split_half(rows):
    groups = defaultdict(dict)
    for row in rows:
        values = groups[(row["split"], row["row_index"], row["position"])]
        key = (row["candidate"], row["repeat"])
        if key in values:
            raise ValueError(f"Duplicate pilot rollout: {key}")
        values[key] = row["answer"] if row["valid"] else None
    expected = {(branch, i) for branch in "AB" for i in range(1, 9)}
    first, second = [], []
    for values in groups.values():
        if values.keys() != expected:
            raise ValueError("Expected A and B with repeat IDs 1 through 8 at every pilot site")
        pair = []
        for start in (1, 5):
            samples = [[values[branch, i] for i in range(start, start + 4)
                        if values[branch, i] is not None] for branch in "AB"]
            if min(map(len, samples)) >= 2:
                pair.append(fork_influence(*samples))
        if len(pair) == 2:
            first.append(pair[0])
            second.append(pair[1])
    correlation = None
    if len(set(first)) > 1 and len(set(second)) > 1:
        correlation = statistics.correlation(first, second)
    return {"sampled_sites": len(groups), "paired_usable_sites": len(first),
            "first_half_I_range": [min(first), max(first)] if first else None,
            "second_half_I_range": [min(second), max(second)] if second else None,
            "pearson_across_sites": correlation}


def compare_prefixes(rows, seed, replicates=2000):
    # Derive the contrast again from its two paired effects before aggregating.
    groups = {name: defaultdict(list) for name in ("overall", "B_farther", "C_farther")}
    coverage = {key: [] for key in ("ab_selected", "c_eligible", "abc_usable", "abc_usable_without_ties")}
    seen = set()
    for row in rows:
        q, pos = row["row_index"], row["position"]
        if row["split"] != "test" or (q, pos) in seen:
            raise ValueError(f"Unexpected split or duplicate site at {q}, {pos}")
        seen.add((q, pos))
        coverage["ab_selected"].append(q)
        if row["c_eligible"]:
            coverage["c_eligible"].append(q)
        if not row["abc_usable"]:
            if row["delta_prefix"] is not None:
                raise ValueError(f"Unusable pair has a contrast at {q}, {pos}")
            continue
        if not row["c_eligible"]:
            raise ValueError(f"Three-way pair without an eligible C at {q}, {pos}")
        coverage["abc_usable"].append(q)
        far = row["farther_candidate"]
        if far == "tie" and row["delta_prefix"] is None:
            continue
        if far not in ("B", "C") or row["delta_prefix"] is None:
            raise ValueError(f"Inconsistent distance ordering at {q}, {pos}")
        near_I, far_I = (row["I_ac"], row["I_ab"]) if far == "B" else (row["I_ab"], row["I_ac"])
        delta = far_I - near_I
        if not math.isclose(delta, row["delta_prefix"], rel_tol=0, abs_tol=1e-12):
            raise ValueError(f"Inconsistent paired effect at {q}, {pos}")
        probabilities = {c["rank"]: c["probability"] for c in row["candidates"]}
        pair = (delta, near_I, far_I, probabilities["B"], probabilities["C"])
        if not all(math.isfinite(value) for value in pair):
            raise ValueError(f"Nonfinite paired record at {q}, {pos}")
        coverage["abc_usable_without_ties"].append(q)
        groups["overall"][q].append(pair)
        groups[f"{far}_farther"][q].append(pair)

    rng = np.random.default_rng(seed)
    estimates = {}
    columns = ("mean_delta_prefix", "mean_I_near", "mean_I_far", "mean_p_B", "mean_p_C")
    for name, by_question in groups.items():
        n = len(by_question)
        result = dict.fromkeys(columns)
        result.update(questions=n, sites=sum(map(len, by_question.values())), ci95=None)
        if n:
            means = np.array([np.mean(by_question[q], axis=0) for q in sorted(by_question)])
            result.update(zip(columns, means.mean(axis=0).tolist()))
            if n >= 2:
                # Each row already contains the mean of all paired sites in one question.
                draws = rng.integers(n, size=(replicates, n))
                bootstrap = means[:, 0][draws].mean(axis=1)
                result["ci95"] = np.quantile(bootstrap, [.025, .975]).tolist()
        estimates[name] = result
    return {
        "coverage": {k: {"questions": len(set(ids)), "sites": len(ids)} for k, ids in coverage.items()},
        "seed": seed, "bootstrap_replicates": replicates, **estimates,
    }


def load_score_table(score_dir, fields):
    summary = json.loads((score_dir / "score_summary.json").read_text())
    table_bytes = (score_dir / "site_scores.parquet").read_bytes()
    # A completed formal sample can have zero selected sites and a zero-column score table.
    table = pq.ParquetFile(pa.BufferReader(table_bytes))
    rows = table.read(columns=fields).to_pylist() if table.metadata.num_rows else []
    return summary, rows, hashlib.sha256(table_bytes).hexdigest()


def adjusted_controls(rows):
    return np.array([[1, r["entropy"], r["entropy"]**2, r["relative_position"],
                      r["probability_mass"], r["log_probability_ratio"]] for r in rows], dtype=float)


def adjusted_distance_slope(controls, z, y, weights):
    """Return the weighted distance coefficient if distance survives adjustment."""
    root = np.sqrt(weights)
    design = controls * root[:, None]
    targets = np.column_stack((z, y)) * root[:, None]
    slopes = np.linalg.lstsq(design, targets, rcond=None)[0]
    z_resid, y_resid = (targets - design @ slopes).T
    if np.linalg.norm(z_resid) <= np.finfo(float).eps * max(design.shape) * np.linalg.norm(targets[:, 0]):
        return None
    return float((z_resid @ y_resid) / (z_resid @ z_resid))


def question_fixed_effects(rows, seed, replicates=2000):
    by_question = defaultdict(list)
    seen = set()
    for row in rows:
        key = row["row_index"], row["position"]
        if key in seen or row["split"] != "test":
            raise ValueError(f"Duplicate site or incorrect split at {key}")
        seen.add(key)
        if row["ab_usable"]:
            if not math.isfinite(row["distance_ab"]):
                raise ValueError(f"Nonfinite distance at {key}")
            by_question[key[0]].append(row)

    counts = {key: {"questions": 0, "sites": 0} for key in ("one_usable_site", "constant_distance", "eligible")}
    sample = []
    for q in sorted(by_question):
        sites = sorted(by_question[q], key=lambda r: r["position"])
        if len(sites) == 1:
            category = "one_usable_site"
        elif len({r["distance_ab"] for r in sites}) == 1:
            category = "constant_distance"
        else:
            category = "eligible"
            sample.extend(sites)
        counts[category]["questions"] += 1
        counts[category]["sites"] += len(sites)

    models = ("pooled", "fixed_effects")
    report = {
        "ab_usable": {"questions": len(by_question), "sites": sum(map(len, by_question.values()))},
        "subsample_flow": counts, "seed": seed, "bootstrap_requested": replicates,
        "bootstrap_draws": 0, "bootstrap_both_identified": 0, "distance_sd": None,
        **{m: {"beta_D": None, "ci95": None, "bootstrap_identified": 0} for m in models},
    }
    if not sample:
        return dict(report, reason="No question has two usable sites and within-question distance variation")

    ids, group, sizes = np.unique([r["row_index"] for r in sample], return_inverse=True, return_counts=True)
    controls = adjusted_controls(sample)
    distance = np.array([r["distance_ab"] for r in sample])
    y = np.array([r["I_ab"] for r in sample], dtype=float)
    if not np.isfinite(controls).all() or not np.isfinite(y).all():
        raise ValueError("Nonfinite fixed-effects regression data")

    # Equal site weights within each question make its within transformation invariant
    # to how many times the bootstrap selects that whole question.
    within = np.column_stack((controls[:, 1:], distance, y))
    for q in range(len(ids)):
        mask = group == q
        block = within[mask]
        offsets = block - block[0]
        within[mask] = offsets - offsets.mean(axis=0)

    def fit(multiplicity):
        weights = multiplicity[group] / sizes[group]
        mask = weights > 0
        d, w = distance[mask], weights[mask]
        centered = d - np.average(d, weights=w)
        sd = float(np.sqrt(np.average(centered**2, weights=w)))
        pooled = adjusted_distance_slope(controls[mask], centered / sd, y[mask], w)
        fixed = adjusted_distance_slope(within[mask, :-2], within[mask, -2] / sd, within[mask, -1], w)
        return sd, (pooled, fixed)

    report["distance_sd"], points = fit(np.ones(len(ids), dtype=int))
    for model, beta in zip(models, points):
        report[model]["beta_D"] = beta
        if beta is None:
            report[model]["reason"] = "Distance has no identifiable residual variation after adjustment"
    if len(ids) == 1 or all(beta is None for beta in points):
        return dict(report, interval_note="Insufficient independent questions or identifiable coefficients")
    rng = np.random.default_rng(seed)
    draws = {m: [] for m in models}
    for _ in range(replicates):
        copies = np.bincount(rng.integers(len(ids), size=len(ids)), minlength=len(ids))
        _, betas = fit(copies)
        report["bootstrap_both_identified"] += int(all(b is not None for b in betas))
        for model, beta in zip(models, betas):
            if beta is not None:
                draws[model].append(beta)
    report["bootstrap_draws"] = replicates
    for model, estimates in draws.items():
        report[model]["bootstrap_identified"] = len(estimates)
        if report[model]["beta_D"] is not None and len(estimates) >= 2:
            report[model]["ci95"] = np.quantile(estimates, [.025, .975]).tolist()
    return report


def run_fixed_effects(score_dir, output_dir):
    fields = ["split", "row_index", "position", "ab_usable", "distance_ab", "I_ab",
              "entropy", "relative_position", "probability_mass", "log_probability_ratio"]
    summary, rows, digest = load_score_table(score_dir, fields)
    result = question_fixed_effects(rows, summary["primary"]["seed"])
    if result["ab_usable"] != summary["coverage"]["ab_usable"]:
        raise ValueError("A/B sample differs from the completed score summary")
    result.update(score_directory=str(score_dir.resolve()), formal_directory=summary["formal_directory"],
                  splits_sha256=summary["splits_sha256"], site_scores_sha256=digest)
    return publish_summary(result, output_dir, "fixed_effects_summary.json")


def run_prefix(score_dir, output_dir):
    fields = ["split", "row_index", "position", "c_eligible", "abc_usable", "farther_candidate",
              "delta_prefix", "I_ab", "I_ac", "candidates"]
    summary, rows, table_digest = load_score_table(score_dir, fields)
    result = compare_prefixes(rows, summary["primary"]["seed"])
    for name, counts in result["coverage"].items():
        if counts != summary["coverage"][name]:
            raise ValueError(f"Scored table differs from the score summary for {name}")
    result.update(score_directory=str(score_dir.resolve()), formal_directory=summary["formal_directory"],
                  splits_sha256=summary["splits_sha256"],
                  site_scores_sha256=table_digest)
    return publish_summary(result, output_dir, "prefix_summary.json")


def publish_summary(result, output_dir, name):
    output_dir.mkdir(parents=True, exist_ok=True)
    destination = output_dir / name
    with TemporaryDirectory(dir=output_dir) as tmp:
        draft = Path(tmp) / destination.name
        draft.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        draft.replace(destination)
    print(json.dumps(result, indent=2))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--pilot-dir", type=Path)
    inputs.add_argument("--score-dir", type=Path, help="Directory with site_scores.parquet and score_summary.json")
    inputs.add_argument("--fixed-effects-dir", type=Path, help="Score directory for the paired fixed-effects analysis")
    parser.add_argument("--use-d-ctx", choices=["yes", "no"], help="Must agree with the recorded study decision")
    args = parser.parse_args()
    if args.pilot_dir is None:
        if args.use_d_ctx:
            parser.error("--use-d-ctx applies only to the pilot diagnostic")
        output_dir = Path(os.environ["RUN_DIR"])
        if args.fixed_effects_dir is not None:
            run_fixed_effects(args.fixed_effects_dir, output_dir)
        else:
            run_prefix(args.score_dir, output_dir)
        return
    directory = args.pilot_dir
    # pilot_summary is published only after all raw output files are committed.
    summary = json.loads((directory / "pilot_summary.json").read_text())
    probe = json.loads((directory / "context_benchmark.json").read_text())
    configured = yaml.safe_load(Path("study.yaml").read_text()).get("use_d_ctx")
    if args.use_d_ctx is None and configured is None:
        parser.error("Record the use_d_ctx decision before running the split-half diagnostic")
    enabled = configured if args.use_d_ctx is None else args.use_d_ctx == "yes"
    if configured is not None and enabled != configured:
        parser.error("The requested use_d_ctx setting differs from the recorded study decision")
    if enabled and not probe["verified"]:
        parser.error("Layer 14 was not verified in this pilot")
    decision_path = directory / "context_decision.json"
    with (directory / ".pilot.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if decision_path.exists():
            if json.loads(decision_path.read_text())["use_d_ctx"] != enabled:
                parser.error("The previously recorded use_d_ctx decision differs")
        else:
            decision = {"use_d_ctx": enabled, "recorded_at": datetime.now(timezone.utc).isoformat()}
            tmp = decision_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(decision) + "\n")
            tmp.replace(decision_path)
        with (directory / "rollouts.jsonl").open() as stream:
            result = split_half(json.loads(line) for line in stream)
        if result["sampled_sites"] != summary["selected_sites"]:
            raise ValueError("Rollout site count differs from pilot summary")
        output = directory / "split_half.json"
        tmp = output.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, indent=2) + "\n")
        tmp.replace(output)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
