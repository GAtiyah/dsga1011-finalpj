import csv
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

from src.figures import describe_cases, draw_distance_figure, draw_figures, entropy_strata, select_cases


class FigureTests(unittest.TestCase):
    @unittest.skipUnless(find_spec("matplotlib"), "Plot rendering requires Matplotlib")
    def test_distance_plot_keeps_raw_values_and_all_five_categories(self):
        rows = [dict(split="test", row_index=i, position=1, distance_ab=x, I_ab=y,
                     pair_category=c, ab_usable=True)
                for i, (x, y, c) in enumerate([(1.08, -.12, "word"), (.17, .7, "number"),
                                              (.75, 0., "mixed"), (.75, 0., "operator"),
                                              (.67, .02, "format_other")])]
        rows.append(dict(rows[0], position=2, I_ab=None, ab_usable=False))
        fit = dict(questions=5, sites=5, beta_D=-.02, ci95=[-.03, .01])
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            draw_distance_figure(path, rows, fit, fit)
            self.assertTrue((path / "figure3.pdf").read_bytes().startswith(b"%PDF-"))
            with (path / "figure3_points.csv").open() as stream:
                exported = list(csv.DictReader(stream))
            for key in ("distance_ab", "I_ab"):
                self.assertEqual([float(r[key]) for r in exported], [r[key] for r in rows[:-1]])
            self.assertEqual([r["pair_category"] for r in exported], [r["pair_category"] for r in rows[:-1]])
            with self.assertRaisesRegex(ValueError, "same usable sample"):
                draw_distance_figure(path, rows, fit, dict(fit, sites=4))

    def test_strata_keep_median_ties_and_give_each_question_equal_weight(self):
        rows = [{"row_index": q, "entropy": h, "distance_ab": d, "I_ab": y}
                for h in (1., 2., 3.) for q, d, y in ((1, 0., 0.), (1, 0., .2), (2, 0., .5), (3, 1., -.1))]
        report = entropy_strata(rows)
        self.assertEqual([g["sites"] for g in report["groups"]], [4, 4, 4])
        for group in report["groups"]:
            self.assertEqual(group["D_median"], 0.)
            self.assertEqual(group["lower_D"]["questions"], 2)
            self.assertAlmostEqual(group["lower_D"]["mean_I"], .3)
            self.assertEqual(group["higher_D"]["mean_I"], -.1)
        tied = entropy_strata([dict(r, entropy=1., distance_ab=.2) for r in rows])["groups"]
        self.assertEqual([g["sites"] for g in tied], [12, 0, 0])
        self.assertIsNone(tied[0]["higher_D"]["mean_I"])
        self.assertIsNone(tied[1]["D_median"])

    def test_cases_use_only_the_upper_tertile_and_break_ties_by_site(self):
        rows = [dict(split="test", row_index=q, position=2, distance_ab=float(q >= 18), I_ab=0.) for q in range(30)]
        # Equal impacts span both halves. The selected sites must still be distinct and reproducible.
        result = select_cases(rows)
        self.assertEqual(select_cases(rows[::-1]), result)
        self.assertEqual((result["D_cutoff"], result["upper_sites"]), (1., 12))
        self.assertEqual([c["row_index"] for c in result["cases"]], [18, 24])
        for q in range(18, 30):
            rows[q]["I_ab"] = (29 - q) / 100
        result = select_cases(rows)
        cases = result["cases"]
        self.assertEqual([c["row_index"] for c in cases], [26, 20])
        traces, by_site = {}, {}
        for c in cases:
            q = c["row_index"]
            traces[q] = {"sites": [2], "question": "How many?", "gold": "3",
                         "reference": {"reference_ids": [10, 20], "reasoning_length": 2}}
            by_site[q, 2] = {"pair_category": "mixed",
                             "candidates": [{"rank": r, "id": i, "text": s, "probability": p}
                                            for r, i, s, p in (("A", 20, " 2", .5), ("B", 30, " three", .3))],
                             "answers_A": ["3"]*10 + ["INVALID"]*2, "answers_B": ["4"]*12,
                             "n_valid_A": 10, "n_valid_B": 12}
        tokenizer = Mock()
        tokenizer.decode.return_value = "Start"
        describe_cases(result, by_site, traces, tokenizer)
        tokenizer.decode.assert_called_with([10], clean_up_tokenization_spaces=False)
        self.assertEqual(cases[0]["A"]["answer_counts"], {"3": 10})
        self.assertEqual(cases[0]["A"]["invalid"], 2)
        self.assertEqual(cases[0]["B"]["text"], " three")

    @unittest.skipUnless(find_spec("matplotlib"), "Plot rendering requires Matplotlib")
    def test_export_both_pdf_figures_with_sparse_cells(self):
        strata = entropy_strata([dict(row_index=7, entropy=1., distance_ab=.5, I_ab=0.)])
        primary = {"beta_D": -.025, "ci95": [-.04, -.001]}
        pair = {"questions": 1, "sites": 1, "ci95": None, "mean_delta_prefix": 0.}
        prefix = dict(overall=dict(pair, ci95=[-.05, .05]), B_farther=pair,
                      C_farther=dict(pair, questions=0, sites=0, mean_delta_prefix=None))
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            draw_figures(path, strata, primary, prefix)
            for name in ("entropy_strata.pdf", "same_prefix.pdf"):
                self.assertTrue((path / name).read_bytes().startswith(b"%PDF-"))
