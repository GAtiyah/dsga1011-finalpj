import csv
from collections import Counter
from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from src.analysis import compare_prefixes, fork_influence, question_fixed_effects, run_fixed_effects, run_prefix
from src.annotation import LABELS
from src.formal import collect_rollouts, export_design, farther_candidate, validate_manifest
from src.score import describe_pair_category, primary_effect, run as run_score, run_pair_categories, run_sensitivity, score_site
from src.traces import TraceGenerator


class FormalTests(unittest.TestCase):
    def setUp(self):
        self.rows = [
            {"split": "test", "order": i + 1, "row_index": idx, "fold": i % 2 + 1}
            for i, idx in enumerate((7, 4, 1))
        ]
        self.config = {
            "sampling": {"seed": 1011, "formal_questions": 3, "folds": 2},
            "formal": {"manifest_sha256": "fixture", "sites_per_question": 3, "blind_questions": 60,
                       "repeats_per_branch": 12, "min_valid_per_branch": 8, "distance_tie_tolerance": 1e-6},
        }

    def test_released_semantic_labels(self):
        path = Path(__file__).resolve().parents[1] / "annotations" / "semantic_labels.json"
        sheet = json.loads(path.read_text())
        self.assertEqual(sheet["labels"], LABELS)
        self.assertEqual(len({item["blind_id"] for item in sheet["items"]}), 60)
        self.assertEqual(Counter(item["label"] for item in sheet["items"]),
                         {"same_step": 33, "changed_step": 2, "indeterminate": 25})

    def test_manifest_and_distance_order(self):
        manifest = {"seed": 1011, "formal": self.rows, "split_sizes": {"test": 10}}
        self.assertEqual(validate_manifest(manifest, self.config, "fixture"), self.rows)
        with self.assertRaises(ValueError):
            validate_manifest(manifest, self.config, "other")
        self.rows[-1]["fold"] = 2
        with self.assertRaises(ValueError):
            validate_manifest(manifest, self.config, "fixture")
        for ab, ac, expected in [(0.5, 0.1, "B"), (0.1, 0.5, "C"), (1e-6, 0.0, "tie")]:
            self.assertEqual(farther_candidate(ab, ac, 1e-6), expected)

    def test_shared_a_near_and_far_sign(self):
        a = ["12"] * 12
        effects = {"B": fork_influence(a, a), "C": fork_influence(a, ["18"] * 12)}
        for ab, ac, expected in [(0.1, 0.5, 1.0), (0.5, 0.1, -1.0)]:
            far = farther_candidate(ab, ac, 1e-6)
            near = "B" if far == "C" else "C"
            self.assertEqual(effects[far] - effects[near], expected)

    def test_interruption_between_ab_and_c_preserves_labels_and_batches(self):
        generator = TraceGenerator.__new__(TraceGenerator)
        generator.sha, generator.config, generator.split = "fixture", self.config, "test"
        generator.sampling = SimpleNamespace(eos_token_id=[151645, 151643], max_new_tokens=1)
        words = {10: "#### ", 20: "2", 21: "3", 22: "4", 99: "."}
        generator.tokenizer = SimpleNamespace(decode=lambda ids, **kw: "".join(words[i] for i in ids))
        candidates = [{"rank": rank, "id": token, "text": words[token], "probability": p}
                      for rank, token, p in zip("ABC", (20, 21, 22), (.5, .3, .1))]

        def reference(order, *, stage, limit):
            self.assertEqual((stage, limit), ("formal", 3))
            sites = []
            if order < 3:
                sites.append({"position": 2, "candidates": candidates, "c_eligible": order == 1,
                              "distance_ab": .3, "prefix_ids": [151643, 10], "replay_argmax": 21 if order == 1 else 20,
                              "replay_logit_gap_ab": -.1 if order == 1 else .1, "entropy": 1.2,
                              "relative_position": .5, "probability_mass": .8, "log_probability_ratio": -.51})
            if order == 1:
                sites[0]["distance_ac"] = .4
            return {"formal_question": self.rows[order - 1], "question": f"Problem {order}", "gold": "2",
                    "input_ids": [151643], "status": "selected" if sites else "missing_answer_boundary",
                    "reference": {"reference_ids": [10, 20, 151645], "reasoning_length": 2,
                                  "answer": "2" if sites else None, "stop_reason": "eos",
                                  "argmax_mismatches": []}, "sites": sites}

        generator.trace_question = Mock(side_effect=reference)
        calls = []

        def generate(input_ids, **kwargs):
            forced = input_ids[:, -1].tolist()
            calls.append(forced)
            self.assertEqual(input_ids[:, :-1].tolist(), [[151643, 10]] * len(forced))
            if calls == [[20] * 12 + [21] * 12, [22] * 12]:
                raise InterruptedError
            if forced == [22] * 12:
                suffix = [151645] * 7 + [99] * 5
            else:
                self.assertEqual(forced, [20] * 12 + [21] * 12)
                suffix = ([151643] * 8 + [99] * 4) * 2
            return torch.cat([input_ids, torch.tensor(suffix).unsqueeze(1)], dim=1)

        generator.model = SimpleNamespace(generate=generate, device="cpu")
        settings = self.config["formal"]
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            directory = Path(tmp)
            checkpoints = directory / "checkpoints"
            checkpoints.mkdir()
            traces, sites, count = export_design(generator, directory, checkpoints, self.rows, settings)
            self.assertEqual(count, 2)
            with self.assertRaises(ValueError):
                generator.rollouts(traces[1], sites[1], "C")
            sheet = directory / "annotation_first" / "sheet.json"
            sheet_data = json.loads(sheet.read_text())
            self.assertEqual({row["question"] for row in sheet_data["items"]}, {"Problem 1", "Problem 2"})
            for item in sheet_data["items"]:
                self.assertEqual(set(item), {"blind_id", "question", "prefix", "candidate_1", "candidate_2", "label"})
                self.assertEqual(item["prefix"], "#### ")
                self.assertEqual({item["candidate_1"], item["candidate_2"]}, {"2", "3"})
            sheet_data["items"][0]["label"] = "indeterminate"
            sheet.write_text(json.dumps(sheet_data))
            with self.assertRaises(InterruptedError):
                collect_rollouts(generator, directory, checkpoints, traces, sites, settings, count)
            self.assertFalse((directory / "formal_summary.json").exists())
            self.assertFalse((directory / "rollouts.jsonl").exists())
            generator.trace_question.reset_mock()
            traces, sites, count = export_design(generator, directory, checkpoints, self.rows, settings)
            generator.trace_question.assert_not_called()
            self.assertEqual(json.loads(sheet.read_text()), sheet_data)
            collect_rollouts(generator, directory, checkpoints, traces, sites, settings, count)
            self.assertEqual(calls, [[20] * 12 + [21] * 12, [22] * 12, [22] * 12, [20] * 12 + [21] * 12])
            rows = [json.loads(line) for line in (directory / "rollouts.jsonl").read_text().splitlines()]
            self.assertEqual(len(rows), 60)
            self.assertEqual(len({(r["row_index"], r["position"], r["candidate_id"], r["repeat"]) for r in rows}), 60)
            self.assertNotEqual(rows[0]["batch_seed"], rows[24]["batch_seed"])
            sites = pq.read_table(directory / "sites.parquet").to_pylist()
            self.assertEqual([s["farther_candidate"] for s in sites], ["C", None])
            with (directory / "sample_flow.csv").open() as stream:
                flow = list(csv.DictReader(stream))
            self.assertEqual([r["ab_selected"] for r in flow], ["1", "1", "0"])
            summary = json.loads((directory / "formal_summary.json").read_text())
            self.assertEqual(summary["rollouts_by_branch"], {"A": 24, "B": 24, "C": 12})
            self.assertEqual(summary["valid_by_branch"], {"A": 16, "B": 16, "C": 7})
            self.assertEqual(summary["coverage"]["ab_usable"], {"questions": 2, "sites": 2})
            self.assertEqual(summary["coverage"]["abc_usable"], {"questions": 0, "sites": 0})

            protocol = {"config": self.config, "splits_sha256": generator.sha, "gpu": "fixture",
                        "generation": {"rollout": vars(generator.sampling)},
                        "code_sha256": {"answers.py": hashlib.sha256(Path("src/answers.py").read_bytes()).hexdigest()}}
            (directory / "formal_protocol.json").write_text(json.dumps(protocol))
            ai_sheet = directory / "semantic_labels.json"
            for item in sheet_data["items"]:
                item["label"] = "indeterminate"
            sheet_data["items"].reverse()
            ai_sheet.write_text(json.dumps(sheet_data))
            output = directory / "analysis"
            audit = run_score(directory, ai_sheet, output)
            scored = pq.read_table(output / "site_scores.parquet").to_pylist()
            self.assertEqual([r["I_ab"] for r in scored], [1., 1.])
            self.assertEqual([r["I_ac"] for r in scored], [None, None])
            self.assertEqual(scored[0]["accuracy_A"], 8 / 12)
            self.assertLess(scored[0]["I_ab_invalid"], scored[0]["I_ab"])
            self.assertEqual(audit["ai_label_summary"]["indeterminate"]["ab_usable"], 2)
            self.assertEqual(audit["replay_details"][0]["replay_winner_original_rank"], "B")
            self.assertIsNone(audit["primary"]["beta_D"])
            prefix_dir = directory / "prefix"
            prefix = run_prefix(output, prefix_dir)
            self.assertEqual(json.loads((prefix_dir / "prefix_summary.json").read_text()), prefix)
            self.assertEqual(prefix["overall"]["sites"], 0)
            self.assertIsNone(prefix["overall"]["mean_delta_prefix"])
            fe = run_fixed_effects(output, prefix_dir)
            self.assertEqual(json.loads((prefix_dir / "fixed_effects_summary.json").read_text()), fe)
            self.assertEqual(fe["subsample_flow"]["one_usable_site"], {"questions": 2, "sites": 2})
            self.assertIsNone(fe["fixed_effects"]["beta_D"])
            sensitivity = run_sensitivity(output, prefix_dir)
            self.assertEqual(json.loads((prefix_dir / "sensitivity_summary.json").read_text()), sensitivity)
            self.assertFalse(sensitivity["use_d_ctx"])
            self.assertEqual(sensitivity["invalid_all_sites"]["sites"], 2)
            ai_sheet.write_text(json.dumps(dict(sheet_data, labels={**LABELS, "extra": "Unknown"})))
            with self.assertRaisesRegex(ValueError, "do not match"):
                run_score(directory, ai_sheet, output)
            sheet_data["items"][0]["prefix"] += "modified"
            ai_sheet.write_text(json.dumps(sheet_data))
            with self.assertRaisesRegex(ValueError, "Changed public"):
                run_score(directory, ai_sheet, output)
            sheet_data["items"][0]["prefix"] = "#### "
            ai_sheet.write_text(json.dumps(sheet_data))
            with (directory / "rollouts.jsonl").open("a") as stream:
                stream.write(json.dumps(rows[0]) + "\n")
            with self.assertRaisesRegex(ValueError, "Duplicate rollout"):
                run_score(directory, ai_sheet, output)


class ScoringTests(unittest.TestCase):
    def test_pair_categories_preserve_primary_sample_and_adjust_for_group_offsets(self):
        rows, ds, weights = [], [], []
        for q in range(12):
            n = 1 + q % 3
            for j in range(n):
                word = (q + j) % 2 == 0
                d = .1 + .4 * word + q / 70 + j / 60
                rows.append(dict(split="test", row_index=q, position=j+1, pair_category="word" if word else "mixed",
                                 ab_usable=True, distance_ab=d, I_ab=.04*d + .2*word - .01,
                                 entropy=1., relative_position=.5, probability_mass=.8, log_probability_ratio=-.3))
                ds.append(d)
                weights.append(1 / n)
        rows.append(dict(rows[0], row_index=12, ab_usable=False, pair_category="number", I_ab=None))
        primary = primary_effect(rows, seed=1011, replicates=20)
        coverage = {"ab_selected": {"questions": 13, "sites": 25}, "ab_usable": {"questions": 12, "sites": 24}}
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            directory = Path(tmp)
            table = directory / "site_scores.parquet"
            pq.write_table(pa.Table.from_pylist(rows), table)
            summary = dict(formal_directory=tmp, splits_sha256="fixture", coverage=coverage, primary=primary)
            (directory / "score_summary.json").write_text(json.dumps(summary))
            result = run_pair_categories(directory, directory / "out")
            self.assertEqual(result, json.loads((directory / "out/pair_category_summary.json").read_text()))
            self.assertEqual(result["site_scores_sha256"], hashlib.sha256(table.read_bytes()).hexdigest())
            self.assertEqual(result["coverage"], coverage)
            groups = result["categories"]
            words = [r for r in rows if r["pair_category"] == "word"]
            self.assertEqual(groups["word"]["usable"], {"questions": len({r["row_index"] for r in words}),
                                                        "sites": len(words)})
            np.testing.assert_allclose(groups["word"]["I_usable_quartiles"],
                                       np.quantile([r["I_ab"] for r in words], [.25, .5, .75]))
            self.assertEqual(groups["number"]["selected"]["sites"], 1)
            self.assertIsNone(groups["number"]["I_usable_quartiles"])
            self.assertIsNone(groups["operator"]["D_selected_quartiles"])
            self.assertEqual(sum(g["usable"]["sites"] for g in groups.values()), 24)
            sd = np.sqrt(np.average((np.array(ds) - np.average(ds, weights=weights))**2, weights=weights))
            adjusted = result["category_adjusted"]
            self.assertEqual((adjusted["questions"], adjusted["sites"], adjusted["bootstrap_identified"]), (12, 24, 20))
            self.assertAlmostEqual(adjusted["beta_D"], .04 * sd)
            self.assertGreater(primary["beta_D"], adjusted["beta_D"])
            pq.write_table(pa.Table.from_pylist([*rows, rows[0]]), table)
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                run_pair_categories(directory, directory / "out")

    def test_pair_correlation_gives_each_question_equal_weight(self):
        rows = [dict(row_index=q, distance_ab=d, I_ab=y, ab_usable=True)
                for q, d, y in [(10, 0., 0.), (10, 1., .2), (11, 2., .1)]]
        key = "question_weighted_pearson_D_I"
        self.assertAlmostEqual(describe_pair_category(rows)[key], .25 / np.sqrt(.6875 * .5))
        self.assertIsNone(describe_pair_category(rows[:2])[key])
        self.assertIsNone(describe_pair_category([dict(r, I_ab=0.) for r in rows])[key])

    def test_sensitivities_keep_all_repeats_and_use_the_primary_context_sample(self):
        rows = []
        for i, (a, b) in enumerate([("2", "2"), ("2", "3"), ("INVALID", "INVALID"), ("INVALID", "2")]):
            rows.append(dict(split="test", row_index=i, position=1, entropy=1., relative_position=.5,
                             probability_mass=.8, log_probability_ratio=.1, distance_ab=(i + 1) / 10,
                             distance_ctx_ab=[.3, .1, None, None][i], ab_usable=i < 2,
                             I_ab=float(a != b) if i < 2 else None, I_ab_invalid=float(a != b),
                             answers_A=[a] * 12, answers_B=[b] * 12))
        primary = primary_effect(rows, seed=1011, replicates=25)
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            directory = Path(tmp)
            config = {"sampling": {"seed": 1011}, "formal": {"repeats_per_branch": 12}, "use_d_ctx": True}
            protocol = {"config": config, "splits_sha256": "fixture"}
            (directory / "formal_protocol.json").write_text(json.dumps(protocol))
            coverage = {"ab_selected": {"questions": 4, "sites": 4}, "ab_usable": {"questions": 2, "sites": 2}}
            summary = dict(formal_directory=tmp, splits_sha256="fixture", primary=primary, coverage=coverage)
            (directory / "score_summary.json").write_text(json.dumps(summary))
            table = directory / "site_scores.parquet"
            pq.write_table(pa.Table.from_pylist(rows), table)
            result = run_sensitivity(directory, directory / "out")
            self.assertEqual(result["primary"], primary)
            full = result["invalid_all_sites"]
            self.assertEqual((full["questions"], full["sites"]), (4, 4))
            d = np.array([.1, .2, .3, .4])
            self.assertAlmostEqual(full["beta_D"], np.polyfit(d, [0, 1, 0, 1], 1)[0] * d.std())
            context = result["layer14_context"]
            self.assertEqual((context["questions"], context["sites"]), (2, 2))
            self.assertAlmostEqual(context["beta_D"], -.5)
            rows[0]["distance_ctx_ab"] = None
            pq.write_table(pa.Table.from_pylist(rows), table)
            with self.assertRaisesRegex(ValueError, "distance_ctx_ab"):
                run_sensitivity(directory, directory / "out")
            rows[3]["answers_A"].pop()
            pq.write_table(pa.Table.from_pylist(rows), table)
            with self.assertRaisesRegex(ValueError, "Missing A/B repeat"):
                run_sensitivity(directory, directory / "out")

    def test_paired_fixed_effects_match_explicit_question_intercepts(self):
        by_question = []
        for q in range(8):
            sites = []
            for j in range(2 + q % 2):
                d = (2*q + j) / 20
                sites.append(dict(split="test", row_index=q, position=j+1, ab_usable=True,
                                  distance_ab=d, I_ab=.08*q - .3*d, entropy=1., relative_position=.5,
                                  probability_mass=.75, log_probability_ratio=-.2))
            by_question.append(sites)
        rows = [s for sites in by_question for s in sites]
        # One question has only one usable site. The other has two identical usable distances.
        excluded = [dict(rows[0], row_index=8), dict(rows[1], row_index=8, ab_usable=False),
                    dict(rows[0], row_index=9), dict(rows[0], row_index=9, position=2)]
        result = question_fixed_effects(rows + excluded, seed=17, replicates=40)
        self.assertEqual(result["subsample_flow"], {"eligible": {"questions": 8, "sites": 20},
                         "one_usable_site": {"questions": 1, "sites": 1},
                         "constant_distance": {"questions": 1, "sites": 2}})

        def dummy_fit(draw):
            # Give each bootstrap copy its own intercept and a total weight of one.
            d, y, weights, copy_id = [], [], [], []
            for i, q in enumerate(draw):
                for r in by_question[q]:
                    d.append(r["distance_ab"])
                    y.append(r["I_ab"])
                    weights.append(1 / len(by_question[q]))
                    copy_id.append(i)
            w = np.asarray(weights)
            centered = np.asarray(d) - np.average(d, weights=w)
            z = centered / np.sqrt(np.average(centered**2, weights=w))
            dummies = np.eye(len(draw))[copy_id]
            roots = np.sqrt(w)
            estimates = []
            for intercepts in (np.ones((len(d), 1)), dummies):
                x = np.column_stack((intercepts, z)) * roots[:, None]
                estimates.append(np.linalg.lstsq(x, np.asarray(y) * roots, rcond=None)[0][-1])
            return estimates

        points = dummy_fit(range(8))
        self.assertGreater(points[0], 0.)
        self.assertLess(points[1], 0.)
        rng = np.random.default_rng(17)
        draws = [dummy_fit(rng.integers(8, size=8)) for _ in range(40)]
        self.assertEqual(result["bootstrap_both_identified"], 40)
        for i, model in enumerate(("pooled", "fixed_effects")):
            self.assertAlmostEqual(result[model]["beta_D"], points[i])
            np.testing.assert_allclose(result[model]["ci95"], np.quantile(draws, [.025, .975], axis=0)[:, i])

    def test_fixed_effects_distance_absorbed_by_squared_entropy(self):
        rows = []
        for q in range(8):
            for j in range(2):
                h = (q+1)/32 + j/4
                rows.append(dict(split="test", row_index=q, position=j+1, ab_usable=True,
                                 distance_ab=q/8 + h**2, I_ab=h/8, entropy=h, relative_position=.5,
                                 probability_mass=.75, log_probability_ratio=-.25))
        result = question_fixed_effects(rows, seed=17, replicates=8)
        self.assertIsNotNone(result["pooled"]["beta_D"])
        self.assertIsNone(result["fixed_effects"]["beta_D"])
        self.assertIsNone(result["fixed_effects"]["ci95"])
        self.assertIn("reason", result["fixed_effects"])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            question_fixed_effects(rows + rows[:1], 17)

    def test_prefix_comparison_reuses_each_pair_and_weights_whole_questions(self):
        candidates = [{"rank": "B", "probability": .3}, {"rank": "C", "probability": .2}]
        first = dict(split="test", row_index=10, position=1, c_eligible=True, abc_usable=True,
                     farther_candidate="B", I_ab=.75, I_ac=.25, delta_prefix=.5, candidates=candidates)
        rows = [first,
                dict(first, position=2, farther_candidate="C", I_ab=.125, I_ac=.125, delta_prefix=0.),
                dict(first, row_index=20, I_ab=-.25, I_ac=.5, delta_prefix=-.75),
                dict(first, row_index=30, farther_candidate="tie", delta_prefix=None),
                dict(first, row_index=40, abc_usable=False, delta_prefix=None)]
        report = compare_prefixes(rows, 1011)
        self.assertEqual(report["coverage"]["abc_usable"], {"sites": 4, "questions": 3})
        self.assertEqual(report["coverage"]["abc_usable_without_ties"], {"sites": 3, "questions": 2})
        self.assertEqual(report["overall"]["mean_delta_prefix"], -.25)
        self.assertEqual(report["overall"]["ci95"], [-.75, .25])
        self.assertEqual(report["B_farther"]["mean_delta_prefix"], -.125)
        self.assertIsNone(report["C_farther"]["ci95"])
        flipped = dict(first, farther_candidate="C", delta_prefix=-.5)
        self.assertEqual(compare_prefixes([flipped], 1011)["overall"]["mean_delta_prefix"], -.5)
        with self.assertRaisesRegex(ValueError, "paired effect"):
            compare_prefixes([dict(first, delta_prefix=-.5)], 1011)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            compare_prefixes([first, first], 1011)

    def test_valid_shared_prefix_with_ties_and_negative_influence(self):
        trace = {"formal_question": {"fold": 1}, "input_ids": [12], "gold": "2",
                 "reference": {"reference_ids": [10], "reasoning_length": 1, "answer": "2", "stop_reason": "eos"}}
        site = {"split": "test", "row_index": 3, "position": 1, "fold": 1, "prefix_ids": [12],
                "candidates": [{"id": 10}, {"id": 11}, {"id": 13}], "replay_argmax": 10,
                "c_eligible": True, "distance_ab": .2, "distance_ac": .5, "farther_candidate": "C"}
        mixed = ["1"] * 6 + ["2"] * 6
        branches = {"A": mixed, "B": mixed, "C": ["3"] * 12}
        settings = {"min_valid_per_branch": 8, "distance_tie_tolerance": 1e-6}
        row = score_site(site, branches, trace, settings)
        self.assertLess(row["I_ab"], 0.)
        self.assertGreater(row["delta_prefix"], 0.)
        self.assertAlmostEqual(row["delta_prefix"], row["I_ac"] - row["I_ab"])
        site.update(distance_ac=.2, farther_candidate="tie")
        row = score_site(site, branches, trace, settings)
        self.assertTrue(row["abc_usable"])
        self.assertIsNone(row["delta_prefix"])
        branches["A"] = ["INVALID"] * 5 + ["1"] * 7
        self.assertIsNone(score_site(site, branches, trace, settings)["I_ab"])

    def test_primary_regression_question_weights_and_refitted_bootstrap(self):
        rows = []
        # Exactly linear in distance, with unequal site counts per question.
        for q in range(12):
            for k in range(q % 3 + 1):
                d = q + k / 4
                rows.append(dict(ab_usable=True, row_index=q, entropy=1., relative_position=.5, probability_mass=.7,
                                 log_probability_ratio=-.1, distance_ab=d, I_ab=.02 * d - .05))

        def expected_beta(draw):
            ds, weights = [], []
            for q in draw:
                group = [r["distance_ab"] for r in rows if r["row_index"] == q]
                ds.extend(group)
                weights.extend([1 / len(group)] * len(group))
            ds = np.asarray(ds)
            return .02 * np.sqrt(np.average((ds - np.average(ds, weights=weights)) ** 2, weights=weights))

        rng = np.random.default_rng(18)
        draws = [expected_beta(rng.integers(12, size=12)) for _ in range(40)]
        result = primary_effect(rows, seed=18, replicates=40)
        self.assertAlmostEqual(result["beta_D"], expected_beta(range(12)))
        np.testing.assert_allclose(result["ci95"], np.quantile(draws, [.025, .975]))
        self.assertEqual(result["bootstrap_identified"], 40)
