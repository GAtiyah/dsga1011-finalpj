import csv
from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from src.cv import cross_validate, held_out_predictions, run


class CrossValidationTests(unittest.TestCase):
    def setUp(self):
        self.folds = {q: q % 5 + 1 for q in range(15)}
        self.rows = []
        for q, fold in self.folds.items():
            for k in range(1 + q % 3):
                d = (q + .1 * k) / 20
                self.rows.append(dict(split="test", row_index=q, position=k+1, fold=fold, ab_usable=True,
                                      entropy=1., relative_position=.4, probability_mass=.8, log_probability_ratio=-.3,
                                      distance_ab=d, I_ab=d**2 - .1 + .03 * k))
        self.rows.append(dict(self.rows[0], position=9, ab_usable=False, I_ab=None, distance_ab=1000.))

    def direct_mse(self, draws):
        # Explicit copies of whole questions, using the intercept-only and straight-line fits
        # induced by this fixture's constant controls. Average losses by question.
        losses = []
        for holdout in range(1, 6):
            predictors, outcomes, weights = [], [], []
            for q in draws:
                if self.folds[q] == holdout:
                    continue
                sites = [r for r in self.rows if r["ab_usable"] and r["row_index"] == q]
                predictors.extend(r["distance_ab"] for r in sites)
                outcomes.extend(r["I_ab"] for r in sites)
                weights.extend([1 / len(sites)] * len(sites))
            x, y = np.array(predictors), np.array(outcomes)
            xmean, ymean = np.average(x, weights=weights), np.average(y, weights=weights)
            slope = np.average((x-xmean) * (y-ymean), weights=weights) / np.average((x-xmean)**2, weights=weights)
            for q in draws:
                if self.folds[q] == holdout:
                    residuals = []
                    for r in self.rows:
                        if r["ab_usable"] and r["row_index"] == q:
                            base = r["I_ab"] - ymean
                            residuals.append([base**2, (base - slope * (r["distance_ab"] - xmean))**2])
                    losses.append(np.mean(residuals, axis=0))
        return np.mean(losses, axis=0)

    def test_refits_paired_models_for_stratified_question_draws(self):
        report, predictions = cross_validate(self.rows, self.folds, seed=7, replicates=40)
        self.assertEqual((report["sites"], report["questions"], len(predictions)), (30, 15, 30))
        base, full = self.direct_mse(list(self.folds))
        np.testing.assert_allclose(list(report["question_mean_mse"].values()), [base, base, full, base, full])
        self.assertAlmostEqual(report["delta_mse"], base-full)
        rng = np.random.default_rng(7)
        deltas = []
        for _ in range(40):
            draws = []
            for fold in range(1, 6):
                ids = np.array([q for q, f in self.folds.items() if f == fold])
                draws.extend(ids[rng.integers(len(ids), size=len(ids))])
            base, full = self.direct_mse(draws)
            deltas.append(base-full)
        self.assertEqual(report["bootstrap_estimable"], 40)
        np.testing.assert_allclose(report["ci95"], np.quantile(deltas, [.025, .975]))
        for contrast in report["distance_gains"].values():
            self.assertAlmostEqual(contrast["delta_mse"], report["delta_mse"])
            self.assertEqual(contrast["bootstrap_estimable"], 40)
            np.testing.assert_allclose(contrast["ci95"], report["ci95"])

    def test_new_baselines_use_only_training_questions_and_the_specified_columns(self):
        rows = [dict(r, entropy=.1 * (1 + (r["row_index"] + r["position"]) % 6),
                     relative_position=.04 * r["row_index"] + .03 * r["position"])
                for r in self.rows if r["ab_usable"]]
        report, pred = cross_validate(rows, self.folds, seed=1011, replicates=3)
        for fold in range(1, 6):
            train = [r for r in rows if r["fold"] != fold]
            means = [np.mean([r["I_ab"] for r in train if r["row_index"] == q])
                     for q in self.folds if self.folds[q] != fold]
            root = np.sqrt([1 / (1 + r["row_index"] % 3) for r in train])

            def predictors(r):
                h = r["entropy"]
                return [1., h, h*h, r["distance_ab"]]

            x = np.array([predictors(r) for r in train])
            y = np.array([r["I_ab"] for r in train])
            coef = np.linalg.lstsq(x * root[:, None], y * root, rcond=None)[0]
            for r, p in zip(rows, pred):
                if r["fold"] == fold:
                    self.assertAlmostEqual(p["prediction_training_mean"], np.mean(means))
                    self.assertAlmostEqual(p["prediction_entropy_plus_D"], np.dot(predictors(r), coef))
        mse = report["question_mean_mse"]
        self.assertAlmostEqual(report["distance_gains"]["entropy"]["delta_mse"],
                               mse["entropy"] - mse["entropy_plus_D"])
        self.assertAlmostEqual(report["delta_mse"], mse["adjusted"] - mse["adjusted_plus_D"])

    def test_heldout_outcomes_and_distance_scaling(self):
        original, p = cross_validate(self.rows, self.folds, 8, replicates=2)
        changed = [dict(r, I_ab=500.) if r["fold"] == 1 and r["ab_usable"] else r for r in self.rows]
        _, altered = cross_validate(changed, self.folds, 8, replicates=2)
        for a, b in zip(p, altered):
            if a["fold"] == 1:
                for model in original["question_mean_mse"]:
                    self.assertEqual(a[f"prediction_{model}"], b[f"prediction_{model}"])
        perturbed = [dict(r, distance_ab=100.) if r["fold"] == 1 else r for r in self.rows]
        result, _ = cross_validate(perturbed, self.folds, 8, replicates=2)
        self.assertEqual(original["folds"][0], result["folds"][0])
        train_means = [np.mean([r["distance_ab"] for r in self.rows if r["ab_usable"] and r["row_index"] == q])
                       for q, f in self.folds.items() if f != 1]
        self.assertAlmostEqual(result["folds"][0]["train_distance_mean"], float(np.mean(train_means)))

    def test_scores_all_five_models_and_checks_saved_fold_and_manifest(self):
        with TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
            path = Path(temp)
            splits = path / "splits.json"
            manifest = {"seed": 1011, "formal": [{"row_index": q, "fold": f, "split": "test"}
                                                for q, f in self.folds.items()]}
            splits.write_text(json.dumps(manifest))
            summary = {"splits_sha256": hashlib.sha256(splits.read_bytes()).hexdigest(),
                       "preselected_questions": 15, "coverage": {"ab_usable": {"questions": 15, "sites": 30}},
                       "formal_directory": "/fixture/formal"}
            (path / "score_summary.json").write_text(json.dumps(summary))
            table = path / "site_scores.parquet"
            pq.write_table(pa.Table.from_pylist(self.rows), table)
            out = path / "outputs"
            result = run(path, splits, out, replicates=3)
            self.assertEqual(result, json.loads((out / "cv_summary.json").read_text()))
            with (out / "oof_predictions.csv").open() as stream:
                records = list(csv.DictReader(stream))
            self.assertEqual(len({(r["row_index"], r["position"]) for r in records}), 30)
            for model in ("training_mean", "entropy", "entropy_plus_D", "adjusted", "adjusted_plus_D"):
                self.assertTrue(all(r[f"prediction_{model}"] for r in records))
            self.rows[0]["fold"] = 2
            pq.write_table(pa.Table.from_pylist(self.rows), table)
            with self.assertRaisesRegex(ValueError, "fold"):
                run(path, splits, out, replicates=3)
            splits.write_text(splits.read_text() + "\n")
            with self.assertRaisesRegex(ValueError, "digest"):
                run(path, splits, out, replicates=3)

    def test_rank_deficient_fit_and_empty_sample(self):
        x = np.array([[1., 2.], [1., 2.]])
        y, w = np.array([2., 4.]), np.array([1., 3.])
        np.testing.assert_allclose(held_out_predictions(x, y, w, x[:1]), [3.5])
        self.assertIsNone(held_out_predictions(x, y, w, np.array([[1., 3.]])))
        report, records = cross_validate([], self.folds, 1, replicates=5)
        self.assertIsNone(report["delta_mse"])
        self.assertEqual(records, [])
