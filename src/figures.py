"""Plot the entropy-stratified and same-prefix results and select the two planned examples."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from transformers import AutoTokenizer

from src.analysis import compare_prefixes, load_score_table, publish_summary
from src.score import INVALID, site_counts, site_key


def entropy_strata(rows):
    if not rows:
        return {"H_cutoffs": [], "groups": []}
    cutoffs = np.quantile([r["entropy"] for r in rows], [1/3, 2/3])
    bins = [[], [], []]
    for row in rows:
        bins[np.searchsorted(cutoffs, row["entropy"], side="left")].append(row)
    groups = []
    for sites in bins:
        median = float(np.median([r["distance_ab"] for r in sites])) if sites else None
        group = {**site_counts(sites), "D_median": median}
        for label, high in (("lower_D", False), ("higher_D", True)):
            cell = [r for r in sites if (r["distance_ab"] > median) == high]
            by_question = defaultdict(list)
            for row in cell:
                by_question[row["row_index"]].append(row["I_ab"])
            means = [np.mean(vals) for vals in by_question.values()]
            group[label] = {**site_counts(cell), "mean_I": float(np.mean(means)) if means else None}
        groups.append(group)
    return {"H_cutoffs": cutoffs.tolist(), "groups": groups}


def select_cases(rows):
    """Split the upper distance tertile into rank halves, breaking influence ties by site ID."""
    if not rows:
        return {"D_cutoff": None, "upper_sites": 0, "I_median": None, "cases": []}
    cutoff = float(np.quantile([r["distance_ab"] for r in rows], 2/3))
    upper = sorted((r for r in rows if r["distance_ab"] >= cutoff), key=lambda r: (r["I_ab"], site_key(r)))
    split = (len(upper) + 1) // 2
    cases = []
    for name, half in (("lower_I", upper[:split]), ("upper_I", upper[split:])):
        if half:
            # The two central values are equally near the median of an even-sized half.
            n = len(half)
            middle = (half[(n-1)//2]["I_ab"], half[n//2]["I_ab"])
            center = float(np.mean(middle))
            row = min((r for r in half if r["I_ab"] in middle), key=site_key)
            cases.append(dict(half=name, half_sites=len(half), half_median_I=center, row_index=row["row_index"],
                              position=row["position"], D=row["distance_ab"], I=row["I_ab"]))
    return {"D_cutoff": cutoff, "upper_sites": len(upper), "I_median": float(np.median([r["I_ab"] for r in upper])),
            "cases": cases}


def describe_cases(selection, by_site, traces, tokenizer):
    for case in selection["cases"]:
        q, pos = case["row_index"], case["position"]
        row, trace = by_site[q, pos], traces[q]
        reference_ids = trace["reference"]["reference_ids"]
        if pos not in trace["sites"] or not 1 <= pos <= trace["reference"]["reasoning_length"]:
            raise ValueError(f"Case position differs from the saved reference for question {q}")
        case.update(question=trace["question"], gold=trace["gold"], pair_category=row["pair_category"],
                    prefix=tokenizer.decode(reference_ids[:pos-1], clean_up_tokenization_spaces=False))
        for candidate in row["candidates"][:2]:
            rank = candidate["rank"]
            answers = row[f"answers_{rank}"]
            counts = Counter(answers)
            invalid = counts.pop(INVALID, 0)
            if sum(counts.values()) != row[f"n_valid_{rank}"]:
                raise ValueError(f"Case answer counts differ for {q}, {pos}, {rank}")
            case[rank] = {"id": candidate["id"], "text": candidate["text"], "p": candidate["probability"],
                          "answer_counts": dict(sorted(counts.items())), "invalid": invalid, "total": len(answers)}


def draw_figures(output, strata, primary, prefix):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
    blue, orange = "#145a76", "#b65023"
    fig, ax = plt.subplots(figsize=(6.4, 3.6), layout="constrained")
    groups = strata["groups"]
    for field, label, offset, color, marker in (("lower_D", "At or below median D", -.09, blue, "o"),
                                               ("higher_D", "Above median D", .09, orange, "s")):
        cells = [(i + offset, g[field]["mean_I"]) for i, g in enumerate(groups) if g[field]["mean_I"] is not None]
        ax.scatter([x for x, y in cells], [y for x, y in cells], color=color, marker=marker, label=label, zorder=3)
    labels = [f"{name}\n{g['sites']} sites" for name, g in zip(("Low H", "Middle H", "High H"), groups)]
    ax.set_xticks(range(len(labels)), labels)
    ax.set_xlim(-.45, 2.45)
    ax.axhline(0, color=".55", lw=.8)
    ax.set(xlabel="Next-token entropy tertile", ylabel="Question-weighted mean fork influence (I)")
    title = "Fork influence within entropy strata"
    if primary["beta_D"] is not None and primary["ci95"] is not None:
        lo, hi = primary["ci95"]
        title += f"\nAll usable sites: adjusted β = {primary['beta_D']:.4f}  (95% CI {lo:.4f} to {hi:.4f})"
    ax.set_title(title, fontsize=11)
    ax.legend(loc="best", fontsize=8)
    fig.savefig(output / "entropy_strata.pdf")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 3.1), layout="constrained")
    labels = []
    ax.axvline(0, color=".55", lw=1, ls="--")
    for i, (key, title) in enumerate((("overall", "All pairs"), ("B_farther", "B farther"), ("C_farther", "C farther"))):
        row = prefix[key]
        labels.append(f"{title}\n{row['questions']} questions, {row['sites']} sites")
        if row["ci95"] is not None:
            ax.hlines(i, *row["ci95"], color=blue, lw=2.2)
        if row["mean_delta_prefix"] is not None:
            ax.scatter(row["mean_delta_prefix"], i, color=blue, zorder=3)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_ylim(len(labels)-.5, -.5)
    ax.set(xlabel="Mean paired difference in I (farther − nearer)", title="Same-prefix contrasts with 95% question-bootstrap intervals")
    # Include the full title even when the question counts leave a wide left margin.
    fig.savefig(output / "same_prefix.pdf", bbox_inches="tight", pad_inches=.08)
    plt.close(fig)


def run(score_dir, output):
    summary, rows, digest = load_score_table(score_dir, None)
    primary = summary["primary"]
    prefix = compare_prefixes(rows, primary["seed"], primary["bootstrap_requested"])
    usable = [r for r in rows if r["ab_usable"]]
    coverage = {**prefix["coverage"], "ab_usable": site_counts(usable)}
    if coverage != summary["coverage"] or any(primary[key] != n for key, n in coverage["ab_usable"].items()):
        raise ValueError("Figure and score samples differ")
    if not all(np.isfinite([r["entropy"], r["distance_ab"], r["I_ab"]]).all() for r in usable):
        raise ValueError("Non-finite data in primary figure sample")
    formal = Path(summary["formal_directory"])
    protocol = json.loads((formal / "formal_protocol.json").read_text())
    if protocol["splits_sha256"] != summary["splits_sha256"]:
        raise ValueError("Formal references and scores use different splits")
    raw = (formal / "traces.jsonl").read_bytes()
    records = [json.loads(line) for line in raw.splitlines()]
    traces = {t["formal_question"]["row_index"]: t for t in records}
    by_site = {site_key(r): r for r in rows}
    if (len(traces) != len(records) or len(traces) != summary["preselected_questions"]
            or any(t["formal_question"]["split"] != "test" for t in records)
            or {(q, p) for q, t in traces.items() for p in t["sites"]} != by_site.keys()):
        raise ValueError("Saved references and scored sites disagree")
    strata = entropy_strata(usable)
    selection = select_cases(usable)
    if selection["cases"]:
        tokenizer = AutoTokenizer.from_pretrained(protocol["config"]["model"]["snapshot_path"], local_files_only=True)
        describe_cases(selection, by_site, traces, tokenizer)
    mass = {}
    for name, sample in (("ab_selected", rows), ("ab_usable", usable)):
        values = [r["probability_mass"] for r in sample]
        mass[name] = {"mean": float(np.mean(values)) if values else None,
                      "quartiles": np.quantile(values, [.25, .5, .75]).tolist() if values else None}
    result = {"score_directory": str(score_dir.resolve()), "formal_directory": str(formal),
              "splits_sha256": summary["splits_sha256"], "site_scores_sha256": digest,
              "traces_sha256": hashlib.sha256(raw).hexdigest(), "coverage": coverage, "primary": primary,
              "top_two_probability_mass": mass, "entropy_strata": strata, "same_prefix": prefix, "case_selection": selection}
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as tmp:
        stage = Path(tmp)
        draw_figures(stage, strata, primary, prefix)
        for path in stage.iterdir():
            path.replace(output / path.name)
    return publish_summary(result, output, "figure_summary.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score-dir", type=Path, required=True)
    args = parser.parse_args()
    run(args.score_dir, Path(os.environ["RUN_DIR"]))
