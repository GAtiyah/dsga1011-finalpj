"""Predict fork influence on held-out questions using the locked formal folds."""

import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from src.analysis import adjusted_controls, load_score_table


# Column order: intercept, H, H^2, relative position, probability mass, log ratio, z(D).
MODELS = {
    "training_mean": (0,),
    "entropy": (0, 1, 2),
    "entropy_plus_D": (0, 1, 2, 6),
    "adjusted": (0, 1, 2, 3, 4, 5),
    "adjusted_plus_D": (0, 1, 2, 3, 4, 5, 6),
}
SITE_FIELDS = ["split", "fold", "row_index", "position", "ab_usable", "I_ab", "entropy",
               "relative_position", "probability_mass", "log_probability_ratio", "distance_ab"]


def held_out_predictions(train, outcomes, weights, test):
    """Weighted OLS; only return held-out predictions identified by the training design."""
    root = np.sqrt(weights)
    design = train * root[:, None]
    u, singular, vt = np.linalg.svd(design, full_matrices=False)
    keep = singular > np.finfo(float).eps * max(design.shape) * singular[0]
    basis = vt[keep]
    coordinates = test @ basis.T
    # Redundant training columns are harmless if the test rows obey the same linear relations.
    if len(basis) < design.shape[1] and not np.allclose(coordinates @ basis, test, rtol=1e-10, atol=1e-12):
        return None
    return (coordinates / singular[keep]) @ (u[:, keep].T @ (outcomes * root))


def cross_validate(rows, question_folds, seed, replicates=2000):
    seen = set()
    for r in rows:
        key = r["row_index"], r["position"]
        if (key in seen or r["split"] != "test" or key[0] not in question_folds
                or r["fold"] != question_folds[key[0]]):
            raise ValueError(f"Duplicate site or incorrect question fold at {key}")
        seen.add(key)
    sample = sorted((r for r in rows if r["ab_usable"]), key=lambda r: (r["row_index"], r["position"]))
    qids, group, sizes = np.unique([r["row_index"] for r in sample], return_inverse=True, return_counts=True)
    folds = sorted(set(question_folds.values()))
    q_folds = np.asarray([question_folds[q] for q in qids])
    site_folds = q_folds[group]
    strata = {f: np.flatnonzero(q_folds == f) for f in folds}
    report = {
        "questions": len(qids), "sites": len(sample), "seed": seed,
        "folds": [{"fold": f, "questions": len(strata[f]), "sites": int(np.sum(site_folds == f))} for f in folds],
        "question_mean_mse": dict.fromkeys(MODELS),
    }
    gains = {k: dict(delta_mse=None, ci95=None, bootstrap_requested=replicates, bootstrap_estimable=0)
             for k in ("adjusted", "entropy")}
    # Keep the original adjusted contrast at the top level for existing readers.
    report.update(distance_gains=gains, **gains["adjusted"])
    if not sample:
        return dict(report, reason="No usable A/B sites"), []
    controls = adjusted_controls(sample)
    d = np.array([r["distance_ab"] for r in sample], dtype=float)
    y = np.array([r["I_ab"] for r in sample], dtype=float)
    if not all(np.isfinite(a).all() for a in (controls, d, y)):
        raise ValueError("Nonfinite outcome or predictor at a usable A/B site")

    def evaluate(multiplicity, diagnostics=False):
        # Every original question or bootstrap copy has one unit of total weight.
        w = multiplicity[group] / sizes[group]
        included = w > 0
        pred = np.full((len(sample), len(MODELS)), np.nan)
        for ordinal, fold in enumerate(folds):
            test = included & (site_folds == fold)
            train = included & (site_folds != fold)
            if not test.any() or not train.any():
                continue
            train_d = d[train]
            if train_d.min() == train_d.max():
                mean, sd = float(train_d[0]), 0.
            else:
                mean = float(np.average(train_d, weights=w[train]))
                sd = float(np.sqrt(np.average((train_d - mean)**2, weights=w[train])))
            if diagnostics:
                report["folds"][ordinal].update(train_distance_mean=mean, train_distance_sd=sd)
            # For constant training D, a distinct held-out D lies outside the training span.
            design = np.column_stack((controls, (d - mean) / (sd or 1.)))
            for j, (name, cols) in enumerate(MODELS.items()):
                if name == "training_mean":
                    pred[test, j] = np.average(y[train], weights=w[train])
                    continue
                x = design[:, cols]
                fitted = held_out_predictions(x[train], y[train], w[train], x[test])
                if fitted is not None:
                    pred[test, j] = fitted
        errors = (pred[included] - y[included, None])**2
        mse = np.average(errors, weights=w[included], axis=0)
        return pred, dict(zip(MODELS, mse))

    pred, mse = evaluate(np.ones(len(qids), dtype=int), diagnostics=True)
    report["question_mean_mse"] = {k: float(v) if np.isfinite(v) else None for k, v in mse.items()}
    records = []
    for r, values in zip(sample, pred):
        record = {k: r[k] for k in ("row_index", "position", "fold", "I_ab")}
        record.update({f"prediction_{k}": float(v) if np.isfinite(v) else None for k, v in zip(MODELS, values)})
        records.append(record)

    for base, gain in gains.items():
        delta = mse[base] - mse[base + "_plus_D"]
        if np.isfinite(delta):
            gain["delta_mse"] = float(delta)
        else:
            gain["reason"] = "A paired model could not predict every held-out site from its training fold"

    rng = np.random.default_rng(seed)
    deltas = {base: [] for base in gains}
    for _ in range(replicates):
        multiplicity = np.zeros(len(qids), dtype=int)
        for ids in strata.values():
            if len(ids):
                sampled = rng.integers(len(ids), size=len(ids))
                multiplicity[ids] = np.bincount(sampled, minlength=len(ids))
        _, boot_mse = evaluate(multiplicity)
        for base in gains:
            delta = boot_mse[base] - boot_mse[base + "_plus_D"]
            if np.isfinite(delta):
                deltas[base].append(float(delta))
    for base, gain in gains.items():
        gain["bootstrap_estimable"] = len(deltas[base])
        if gain["delta_mse"] is not None and len(deltas[base]) >= 2:
            gain["ci95"] = np.quantile(deltas[base], [.025, .975]).tolist()
    report.update(gains["adjusted"])
    return report, records


def run(score_dir, splits_path, output, *, replicates=2000):
    summary, rows, table_digest = load_score_table(score_dir, SITE_FIELDS)
    split_bytes = splits_path.read_bytes()
    digest = hashlib.sha256(split_bytes).hexdigest()
    if digest != summary["splits_sha256"]:
        raise ValueError("Split manifest digest differs from the completed score run")
    manifest = json.loads(split_bytes)
    formal = manifest["formal"]
    question_folds = {q["row_index"]: q["fold"] for q in formal}
    if (len(question_folds) != len(formal) or len(formal) != summary["preselected_questions"]
            or any(q["split"] != "test" for q in formal) or set(question_folds.values()) != set(range(1, 6))):
        raise ValueError("Expected the five locked folds of distinct formal test questions")
    report, records = cross_validate(rows, question_folds, manifest["seed"], replicates)
    if {k: report[k] for k in ("sites", "questions")} != summary["coverage"]["ab_usable"]:
        raise ValueError("Cross-validation sample differs from formal A/B coverage")
    report.update(score_directory=str(score_dir.resolve()), formal_directory=summary["formal_directory"],
                  splits_sha256=digest, site_scores_sha256=table_digest, numpy_version=np.__version__)
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as tmp:
        tmp = Path(tmp)
        fields = ["row_index", "position", "fold", "I_ab", *(f"prediction_{k}" for k in MODELS)]
        predictions = tmp / "oof_predictions.csv"
        with predictions.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(records)
        summary_file = tmp / "cv_summary.json"
        summary_file.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        with (output / ".cv.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            (output / summary_file.name).unlink(missing_ok=True)
            predictions.replace(output / predictions.name)
            summary_file.replace(output / summary_file.name)
    print(json.dumps(report, indent=2), flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score-dir", type=Path, required=True)
    parser.add_argument("--splits", type=Path, required=True, help="splits.json from the preparation job")
    args = parser.parse_args()
    run(args.score_dir, args.splits, Path(os.environ["RUN_DIR"]))
