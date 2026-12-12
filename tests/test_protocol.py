import random
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch

from src.answers import parse_answer
from src.analysis import fork_influence, split_half
from src.annotation import calibration_items
from src.pilot import checkpoint, compare_prompt_quality, quality_summary
from src.rollouts import sample_ab, stopped_row
from src.traces import TraceGenerator, context_distance_ab, reasoning_length, select_sites, token_category


class AnswerTests(unittest.TestCase):
    def test_first_boundary_and_last_value(self):
        text = "#### 1,200\ncalculation\n#### 1200.0\n"
        self.assertEqual(parse_answer(text), {
            "boundary": 0, "source": "####", "answer": "1200", "conflict": False,
        })
        text = "work\n#### 2\nthen\n#### 3"
        self.assertEqual(parse_answer(text)["boundary"], 5)
        self.assertEqual(parse_answer(text)["answer"], "3")

    def test_boxed_fraction_and_conflict(self):
        text = r"so \(\boxed{\frac{1}{2}}\)."
        self.assertEqual(parse_answer(text)["answer"], "1/2")
        self.assertEqual(parse_answer(text)["boundary"], text.index(r"\boxed"))
        self.assertTrue(parse_answer("#### -.25\n" + text)["conflict"])
        self.assertFalse(parse_answer("#### 1/2\n" + text)["conflict"])
        self.assertEqual(parse_answer(r"Use \boxed{4} first." + "\n#### −5")["answer"], "-5")

    def test_invalid_markers(self):
        for text in ("12", "#### 1,20", "#### 1/0", r"\boxed{\frac{1}{2}", r"\boxed{4} then 8"):
            with self.subTest(text=text):
                self.assertIsNone(parse_answer(text)["answer"])


class GenerationTests(unittest.TestCase):
    def test_stop_per_row(self):
        eos = [151645, 151643]
        for ids, expected in (
            ([9, 151645, 151643], ([9, 151645], "eos", 151645)),
            ([151643, 151643, 151643], ([151643], "eos", 151643)),
            ([7, 8, 9], ([7, 8, 9], "length", None)),
            ([7, 8, 151643], ([7, 8, 151643], "eos", 151643)),
        ):
            self.assertEqual(stopped_row(ids, eos, 3), expected)
        with self.assertRaises(ValueError):
            stopped_row([8], eos, 3)

    def test_marker_inside_token(self):
        tokens = ["work", "\n##", "## 12"]
        tokenizer = SimpleNamespace(decode=lambda ids, **kwargs: "".join(tokens[i] for i in ids))
        text = "".join(tokens)
        self.assertEqual(reasoning_length(tokenizer, [0, 1, 2], text, text.index("####")), 1)

    def test_filter_after_entropy_ranking(self):
        def step(pos, entropy, p):
            return {"position": pos, "entropy": entropy, "candidates": [
                {"id": 1}, {"id": 2, "probability": p}, {"id": 3}
            ]}
        steps = [step(1, 2, .049), step(2, 1, .05), step(3, 1, .5)]
        selected, count, eligible = select_sites(steps, {1, 2}, .5, .05, random.Random(0), 2)
        self.assertEqual(([s["position"] for s in selected], count, eligible), ([2], 2, 1))
        self.assertEqual(select_sites(steps, {1}, 1, .05, random.Random(0), 2)[0], [])
        both = select_sites(steps, {1, 2}, 1, .05, random.Random(0), 2)[0]
        self.assertEqual({s["position"] for s in both}, {2, 3})

    def test_forced_prefix_and_full_response_scoring(self):
        # The prompt contains an EOS, and the numerical marker spans the fork.
        def generate(input_ids, **kwargs):
            self.assertEqual(input_ids.tolist(), [[151643, 10, 20], [151643, 10, 21]])
            return torch.cat((input_ids, torch.tensor([[151645, 151643], [40, 41]])), dim=1)

        pieces = {10: "#### ", 20: "12", 21: "18", 40: " ", 41: " "}
        model = SimpleNamespace(device="cpu", generate=generate)
        tokenizer = SimpleNamespace(decode=lambda ids, **kwargs: "".join(pieces[i] for i in ids))
        config = SimpleNamespace(eos_token_id=[151645, 151643], max_new_tokens=2)
        site = {"position": 2, "candidates": [{"rank": "A", "id": 20}, {"rank": "B", "id": 21}]}
        rows = sample_ab(model, tokenizer, [151643], [10, 20, 151645], site, config, 1, 1011, "train", 0, "12")
        self.assertEqual([(r["answer"], r["valid"]) for r in rows], [("12", True), ("18", False)])
        self.assertEqual([r["effective_length"] for r in rows], [1, 2])


class PilotTests(unittest.TestCase):
    def test_prompt_comparison_with_different_coverage(self):
        original = {"questions": 2, "by_question": [{"row_index": 10}, {"row_index": 11}],
                    "reference_answer_sources": {"####": 1, "missing": 1}, "questions_with_sites": 1,
                    "valid_eos_numeric": 12, "rollouts": 16, "truncated": 1}
        retest = dict(original, reference_answer_sources={"####": 2}, valid_eos_numeric=28, rollouts=32)
        result = compare_prompt_quality(original, retest)
        self.assertEqual(result["reference_boundaries"]["retest"], (2, 2))
        self.assertEqual(result["questions_with_sites"]["retest"], (1, 2))
        self.assertEqual(result["valid_rollouts"]["delta_percentage_points"], 12.5)
        with self.assertRaisesRegex(ValueError, "same questions"):
            compare_prompt_quality(original, dict(retest, by_question=list(reversed(retest["by_question"]))))

    def test_context_distance_uses_last_token_in_layer_14(self):
        def backbone(pair, **kwargs):
            self.assertEqual(pair.tolist(), [[10, 20, 4], [10, 20, 9]])
            hidden = torch.ones((2, 3, 2))
            target = hidden.clone()
            target[0, -1] = torch.tensor([1, 0])
            target[1, -1] = torch.tensor([0, 1])
            return SimpleNamespace(hidden_states=[hidden] * 14 + [target, hidden])
        model = SimpleNamespace(device="cpu", model=backbone)
        site = {"prefix_ids": [10, 20], "candidates": [{"id": 4}, {"id": 9}, {"id": 15}]}
        self.assertEqual(context_distance_ab(model, site), 1.0)

    def test_retest_checks_baseline_ids_and_generates_with_new_prompt(self):
        generator = TraceGenerator.__new__(TraceGenerator)
        generator.config = {"prompt_instruction": "new", "sampling": {
            "seed": 1011, "high_entropy_fraction": .2, "min_candidate_probability": .05}}
        generator.prepared_instruction = "original"
        generator.manifest = {"pilot": [{"row_index": 0, "split": "train", "order": 1}]}
        generator.split = "train"
        generator.data = [{"question": "Q", "answer": "#### 3"}]
        generator.first_prompt_ids = [10]
        generator.allowed = set()
        generator.model = generator.greedy = None

        def template(messages, *, tokenize, add_generation_prompt):
            prompt = messages[0]["content"]
            return ([10] if prompt.endswith("original") else [20]) if tokenize else prompt

        generator.tokenizer = SimpleNamespace(apply_chat_template=template, encode=lambda text, **kw: [20])
        with patch("src.traces.reference_trace", return_value=({"boundary": None}, [])) as generate:
            trace = generator.trace_question(1, stage="pilot", limit=2)
            self.assertEqual(generate.call_args.args[2], [20])
            self.assertEqual(trace["prompt"], "Q\n\nnew")
            generator.first_prompt_ids = [999]
            with self.assertRaisesRegex(ValueError, "Original prompt IDs"):
                generator.trace_question(1, stage="pilot", limit=2)

    def test_token_categories(self):
        for token, category in [(" First", "word"), (" 12", "number"), ("+", "operator"),
                                (r"\times", "operator"), (" ", "format_other"), (".", "format_other")]:
            self.assertEqual(token_category(token), category)

    def test_interrupted_batch_replays_once(self):
        def batch():
            return [{"candidate": c, "repeat": i} for c in "AB" for i in range(1, 9)]
        with TemporaryDirectory() as directory:
            path = Path(directory) / "train-5950-pos-25-AB.json"
            with patch.object(Path, "replace", side_effect=InterruptedError), self.assertRaises(InterruptedError):
                checkpoint(path, batch)
            self.assertFalse(path.exists())
            recovered = checkpoint(path, batch)
            self.assertEqual(checkpoint(path, lambda: self.fail("regenerated a committed batch")), recovered)
            self.assertEqual(len({(r["candidate"], r["repeat"]) for r in recovered}), 16)

    def test_influence_and_split_half(self):
        self.assertEqual(fork_influence(["12"] * 4, ["12"] * 4), 0)
        self.assertEqual(fork_influence(["12"] * 4, ["18"] * 4), 1)
        self.assertLess(fork_influence(["1", "2"], ["1", "2"]), 0)
        rows = [{"split": "train", "row_index": 0, "position": pos, "candidate": c, "repeat": i,
                 "valid": True, "answer": "18" if pos == 2 and c == "B" else "12"}
                for pos in (1, 2) for c in "AB" for i in range(1, 9)]
        self.assertAlmostEqual(split_half(rows)["pearson_across_sites"], 1.0)
        flat_first = [dict(row, answer="12") if row["repeat"] <= 4 else row for row in rows]
        diagnostic = split_half(flat_first)
        self.assertIsNone(diagnostic["pearson_across_sites"])
        self.assertEqual(diagnostic["paired_usable_sites"], 2)
        self.assertEqual(diagnostic["first_half_I_range"], [0.0, 0.0])
        self.assertEqual(diagnostic["second_half_I_range"], [0.0, 1.0])
        for row in rows:
            if row["position"] == 2 and row["candidate"] == "A" and row["repeat"] <= 3:
                row.update(valid=False, answer=None)
        self.assertEqual(split_half(rows)["paired_usable_sites"], 1)
        self.assertIsNone(split_half(rows)["pearson_across_sites"])

    def test_quality_denominators(self):
        site = {"probability_mass": .8, "c_eligible": True, "replay_argmax": 1, "candidates": [{"id": 1}]}
        ref = {"argmax_mismatches": [], "source": "####", "stop_reason": "eos"}
        traces = [{"sites": [site], "status": "selected", "reference": ref, "pilot_question": {"row_index": 4}},
                  {"sites": [], "status": "no_eligible_site", "reference": ref, "pilot_question": {"row_index": 7}}]
        rows = [{"candidate": "A", "valid": True, "answer": "12", "stop_reason": "eos", "effective_length": 4,
                 "source": "####", "row_index": 4},
                {"candidate": "B", "valid": False, "answer": "18", "stop_reason": "length", "effective_length": 8,
                 "source": "####", "row_index": 4}]
        summary = quality_summary(traces, [{"seconds": 2, "rows": rows}])
        self.assertEqual((summary["questions"], summary["questions_with_sites"]), (2, 1))
        self.assertEqual((summary["parse_rate"], summary["valid_rate"], summary["truncation_rate"]), (1, .5, .5))
        self.assertEqual(summary["rollout_tokens_per_second"], 6)
        self.assertEqual(summary["by_question"][1]["rollouts"], 0)

    def test_pilot_calibration_masks_rank_and_cuts_before_fork(self):
        traces = [{"pilot_question": {"row_index": i}, "question": f"Q{i}", "gold": "secret",
                   "reference": {"reference_ids": [10, 11, 12]}, "input_ids": [99], "sites": [2, 3]}
                  for i in range(10)]
        choices = [{"rank": r, "id": j, "text": text, "probability": .1}
                   for j, (r, text) in enumerate(zip("ABC", (" word", "\n", "third")))]
        sites = [{"split": "train", "row_index": i, "position": p, "prefix_ids": [99, 10, 11][:p],
                  "candidates": choices, "distance_ab": .9}
                 for i in range(10) for p in (2, 3)]
        tokenizer = SimpleNamespace(decode=lambda ids, **kw: ",".join(map(str, ids)))
        sheet, key = calibration_items(traces, sites, tokenizer, 1011)
        self.assertEqual(len({item["row_index"] for item in key}), 8)
        self.assertEqual((sheet, key), calibration_items(traces, sites[::-1], tokenizer, 1011))
        for item, mapping in zip(sheet, key):
            self.assertEqual(set(item), {"blind_id", "question", "prefix", "candidate_1", "candidate_2", "label"})
            self.assertEqual(item["label"], "")
            self.assertEqual(item["blind_id"], mapping["blind_id"])
            self.assertEqual(item["question"], f"Q{mapping['row_index']}")
            self.assertEqual(item["prefix"], "10" if mapping["position"] == 2 else "10,11")
            self.assertEqual([item["candidate_1"], item["candidate_2"]],
                             [choices[j]["text"] for j in mapping["token_ids"]])
