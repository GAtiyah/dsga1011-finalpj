from contextlib import redirect_stdout
import io
from itertools import combinations
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from src.analysis import fork_influence
from src.answers import parse_answer
from src.diagnostics import locate_restatements, restatement_spans, run, shuffle_influences


class ByteTokenizer:
    def decode(self, ids, **kwargs):
        return bytes(ids).decode(errors="replace")


def trace_for(text, positions, q=3):
    ids = list(text.encode())
    parsed = parse_answer(text)
    return {"sites": positions, "formal_question": {"split": "test", "row_index": q},
            "reference": {"text": text, **parsed, "reference_ids": [*ids, 300], "first_eos_id": 300,
                          "reasoning_length": len(text[:parsed["boundary"]].encode())}}


class DiagnosticTests(unittest.TestCase):
    def test_explicit_restatements_exclude_calculations_and_respect_original_byte_positions(self):
        text = ("8 + 10 = 18.\nThe answer is 8 + 10 = 18.\nCheck if the answer is 18.\n"
                "So the final answer is £18.\n#### 18\nThe answer is 7.")
        start = text.index("So the")
        end = text.index(".\n####")
        def first_byte(i):
            return len(text[:i].encode()) + 1

        pound = first_byte(text.index("£"))
        inside = [first_byte(start), pound, pound+1, first_byte(end)]
        trace = trace_for(text, [1, first_byte(start)-1, *inside, first_byte(end)+1])
        matches = locate_restatements(trace, ByteTokenizer())
        self.assertEqual(len(matches), 1)
        self.assertEqual(matches[0]["text"], "So the final answer is £18.")
        self.assertEqual(matches[0]["positions"], inside)
        boxed = "Answer: 1/2 liter.\n" + r"\boxed{\frac{1}{2}}"
        spans = restatement_spans(trace_for(boxed, [])["reference"])
        self.assertEqual([boxed[a:b] for a, b in spans], ["Answer: 1/2 liter."])
        label = "**Final answer:** " + r"\(\boxed{18}\)."
        ref = trace_for(label + "\n#### 18", [])["reference"]
        self.assertEqual(restatement_spans(ref), [(0, len(label))])

    def test_permutation_preserves_unequal_branch_sizes(self):
        a, b = ["1", "1", "2"], ["3", "3"]
        values = shuffle_influences(a, b, 15, (7, 3), 500)
        pool = a + b
        possible = [fork_influence([pool[i] for i in subset],
                                   [v for i, v in enumerate(pool) if i not in subset])
                    for subset in combinations(range(len(pool)), len(a))]
        self.assertEqual(set(values), set(possible))
        self.assertAlmostEqual(np.mean(possible), 0.)
        self.assertEqual(len(values), 500)
        np.testing.assert_array_equal(values, shuffle_influences(a, b, 15, (7, 3), 500))
        self.assertIsNone(shuffle_influences(["1"], b, 15, (7, 3), 500))

    def test_cpu_job_refits_retained_sample_and_reports_both_permutation_denominators(self):
        text = "2 + 2 = 4.\nSo the answer is 4.\n#### 4"
        positions = [1, text.index("So") + 1, 3, 5]
        trace = trace_for(text, positions)
        rows = []
        for pos, count in zip(positions, (8, 12, 2, 1)):
            row = dict(split="test", row_index=3, position=pos, ab_usable=count >= 8,
                       answers_A=["4"]*12, answers_B=["4"]*count + ["INVALID"]*(12-count),
                       n_valid_A=12, n_valid_B=count, I_ab=0. if count >= 8 else None,
                       distance_ab=pos/50, entropy=.5, relative_position=.4, probability_mass=.7,
                       log_probability_ratio=-.2)
            rows.append(row)
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)
            (root / "traces.jsonl").write_text(json.dumps(trace) + "\n")
            config = {"formal": {"repeats_per_branch": 12, "min_valid_per_branch": 8},
                      "sampling": {"seed": 1011}, "model": {"revision": "rev", "snapshot_path": "test-local"}}
            (root / "formal_protocol.json").write_text(json.dumps({"config": config, "splits_sha256": "fixture"}))
            score = {"formal_directory": str(root), "preselected_questions": 1, "splits_sha256": "fixture",
                     "primary": {"seed": 1011, "bootstrap_requested": 20},
                     "coverage": {"ab_selected": {"sites": 4, "questions": 1}, "ab_usable": {"sites": 2, "questions": 1}}}
            (root / "score_summary.json").write_text(json.dumps(score))
            pq.write_table(pa.Table.from_pylist(rows), root / "site_scores.parquet")
            with patch("src.diagnostics.AutoTokenizer.from_pretrained", return_value=ByteTokenizer()) as load:
                result = run(root, root / "out")
            load.assert_called_once_with("test-local", local_files_only=True)
            rest = result["restatement"]
            self.assertEqual(rest["excluded_usable"], {"sites": 1, "questions": 1})
            self.assertEqual(rest["retained_fit"]["sites"], 1)
            perm = result["permutation"]
            self.assertEqual(perm["estimable"]["sites"], 3)
            self.assertEqual(perm["primary_site_draws"], {"mean": 0., "sd": 0., "p025_p975": [0., 0.]})
            detail = json.loads((root / "out/diagnostic_sites.json").read_text())
            self.assertIsNone(next(s for s in detail["sites"] if s["position"] == 5)["permutation"])
            self.assertEqual(json.loads((root / "out/diagnostic_summary.json").read_text()), result)
