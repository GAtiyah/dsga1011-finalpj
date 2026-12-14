"""Plot the distance, entropy-stratified and same-prefix results from the score table."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from transformers import AutoTokenizer

from src.analysis import compare_prefixes, load_score_table, publish_summary
from src.score import INVALID, PAIR_CATEGORIES, run_pair_categories, site_counts, site_key


def draw_distance_figure(output, rows, primary, adjusted):
    """Keep every usable observation at its measured coordinates, including negative estimates."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    points = sorted((r for r in rows if r["ab_usable"]), key=site_key)
    counts = site_counts(points)
    if not points or len({site_key(r) for r in points}) != len(points):
        raise ValueError("Expected distinct usable A/B sites")
    for fit in (primary, adjusted):
        if any(fit[k] != n for k, n in counts.items()) or fit["beta_D"] is None or fit["ci95"] is None:
            raise ValueError("Distance plot needs both fits on the same usable sample")
    if any(r["pair_category"] not in PAIR_CATEGORIES or
           not np.isfinite([r["distance_ab"], r["I_ab"]]).all() for r in points):
        raise ValueError("Invalid category or nonfinite point in the distance plot")

    fields = ("row_index", "position", "pair_category", "distance_ab", "I_ab")
    with (output / "figure3_points.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(points)

    navy, teal, rust = "#183549", "#126587", "#b4461e"
    with plt.rc_context({"font.size": 9, "pdf.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.right": False, "text.color": navy, "axes.labelcolor": navy}):
        fig, (ax, forest) = plt.subplots(2, 1, figsize=(6.5, 3.95), height_ratios=[2.3, 1],
                                         layout="constrained")
        ax.axhline(0, lw=.7, color="#889ba5", zorder=1)
        ax.grid(axis="y", lw=.45, color="#d8e2e7", zorder=0)
        styles = [(("word",), "Words", "o", teal, 16, .50),
                  (("number",), "Numbers", "^", rust, 36, .95),
                  (("operator", "mixed", "format_other"), "Other", "s", "#347d6f", 19, .68)]
        for cats, label, marker, color, size, alpha in styles:
            group = [r for r in points if r["pair_category"] in cats]
            ax.scatter([r["distance_ab"] for r in group], [r["I_ab"] for r in group],
                       s=size, marker=marker, edgecolors=color, alpha=alpha, linewidths=.75,
                       facecolors="none" if label == "Other" else color, zorder=4 if label == "Numbers" else 3,
                       label=f"{label} ({len(group)})")
        ax.set_title("(a)  Token pairs", loc="left", fontsize=10, fontweight="bold", pad=9)
        ax.legend(loc="lower right", bbox_to_anchor=(1.01, 1.005), ncol=3, frameon=False,
                  columnspacing=.9, handletextpad=.15, fontsize=8)
        ax.set(xlabel="Embedding distance", ylabel="Estimated influence")
        ax.margins(x=.045, y=.11)
        forest.set_title("(b)  Change in estimated influence per SD of distance",
                         loc="left", fontsize=10, fontweight="bold", pad=6)
        forest.axvline(0, color="#80939b", lw=1, ls="--")
        for y, fit in enumerate((adjusted, primary)):
            forest.hlines(y, *fit["ci95"], color=teal, lw=1.6)
            forest.scatter(fit["ci95"], [y, y], color=teal, marker="|", s=44)
            forest.scatter(fit["beta_D"], y, color=teal, s=22, zorder=3)
        forest.set_yticks([0, 1], ["With token category", "Primary model"])
        forest.set_ylim(-.6, 1.6)
        forest.margins(x=.085)
        forest.spines["left"].set_visible(False)
        forest.tick_params(axis="y", length=0)
        fig.savefig(output / "figure3.pdf", bbox_inches="tight", pad_inches=.06)
        plt.close(fig)


def run_distance_plot(score_dir, output):
    # The category analysis uses all five categories even though the legend groups three.
    categories = run_pair_categories(score_dir, output)
    fields = ["split", "row_index", "position", "pair_category", "distance_ab", "I_ab", "ab_usable"]
    _, rows, digest = load_score_table(score_dir, fields)
    if digest != categories["site_scores_sha256"]:
        raise ValueError("Score table changed between fitting and plotting")
    with TemporaryDirectory(dir=output) as tmp:
        stage = Path(tmp)
        draw_distance_figure(stage, rows, categories["primary"], categories["category_adjusted"])
        for path in stage.iterdir():
            path.replace(output / path.name)
    return categories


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
    parser.add_argument("--distance", action="store_true", help="Plot the site data and two regression intervals")
    args = parser.parse_args()
    runner = run_distance_plot if args.distance else run
    runner(args.score_dir, Path(os.environ["RUN_DIR"]))
