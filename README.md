# Does token embedding distance predict changes in numerical answers?

We study competing next tokens in Qwen2.5-1.5B-Instruct solutions to GSM8K problems. At each selected position, we force one candidate token at a time and sample continuations. We estimate the influence of that choice by subtracting average within-branch answer disagreement from cross-branch disagreement.

The main analysis uses 133 positions from 75 questions. A larger embedding distance was associated with lower estimated influence after adjusting for uncertainty, position and candidate probabilities. The association weakened after accounting for token type. On held-out questions, the training mean had the lowest observed prediction error.

## Environment and inputs

Run from the repository root on Linux with Python 3.12. The original run used one A100-SXM4-80GB, BF16 inference, FP32 probability calculations and NumPy 2.5.5 for analysis. On a cluster, use a compute allocation. Generation and the optional Figure 1 replay require a CUDA GPU.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python -m unittest discover -s tests -v
```

Download the exact model, tokenizer and GSM8K main split revisions listed in `study.yaml` once, with network access. The experiments load the snapshots from local disk.

```bash
python - <<'PY'
from pathlib import Path
import yaml
from huggingface_hub import snapshot_download

study = yaml.safe_load(Path("study.yaml").read_text())
for kind in ("model", "dataset"):
    resource = study[kind]
    files = list(resource["data_files"].values()) if kind == "dataset" else None
    snapshot_download(
        repo_id=resource["repo_id"],
        repo_type=kind,
        revision=resource["revision"],
        local_dir=resource["snapshot_path"],
        allow_patterns=files,
    )
PY
python -m src.prepare --output-dir results/prepare
```

Preparation checks the data and model, then creates the 20-question training pilot, 200-question test sample and five question-level folds with seed 1011. The formal run checks the SHA-256 of `results/prepare/splits.json` against `formal.manifest_sha256` in `study.yaml`.

## Formal experiment

Run the first command on a GPU. Each site gets 12 continuations from A and 12 from B, plus 12 from C when eligible. To resume an interrupted run, append `--resume-dir results/formal` to the same command with the same environment.

```bash
RUN_DIR=results/formal python -m src.formal --prepared results/prepare
RUN_DIR=results/score python -m src.score --formal-dir results/formal --annotations annotations/semantic_labels.json
```

Codex (AI) labeled 60 blinded token pairs in a single pass. The English labels in `annotations/semantic_labels.json` preserve the original judgments for the same mathematical step (`same_step`), a change in the step (`changed_step`) and cases with insufficient context (`indeterminate`).

Scoring checks each identifier, question, prefix and token pair against the generated blind sheet. GPU and software differences can change the sampled sites. If the sample changes, scoring stops. Label a copy of `results/formal/annotation_first/sheet.json` for the new sample and pass it to `--annotations`.

## Analyses and figures

These CPU stages share `results/score/site_scores.parquet`. Keep the formal run directory in place for the analyses that read the saved references and protocol.

```bash
RUN_DIR=results/prefix python -m src.analysis --score-dir results/score
RUN_DIR=results/cv python -m src.cv --score-dir results/score --splits results/prepare/splits.json
RUN_DIR=results/fixed-effects python -m src.analysis --fixed-effects-dir results/score
RUN_DIR=results/sensitivity python -m src.score --score-dir results/score
RUN_DIR=results/categories python -m src.figures --distance --score-dir results/score
RUN_DIR=results/diagnostics python -m src.diagnostics --score-dir results/score
RUN_DIR=results/figures python -m src.figures --score-dir results/score
```

The formal run sampled 315 A/B positions. Of these, 133 met the validity threshold for A/B and 63 did so for all three branches. The estimated slope per standard deviation of distance was −0.02770 before adding token type and −0.00879 after adding it. At a fixed prefix, the mean difference in influence between the farther and nearer alternatives was −0.00736.

### Table 2 · Prediction on held-out questions

The five models use the same question-level folds. Each training question has equal weight, and each test question contributes its mean squared error across its usable positions. We standardize distance within each training fold. The entropy baseline uses entropy and its square. The adjusted baseline adds relative position, the combined probability of A and B, and the log probability ratio of B to A.

| Model | Held-out MSE |
| --- | ---: |
| Training mean | 0.009817 |
| Entropy only | 0.011234 |
| Entropy plus distance | 0.011152 |
| Adjusted baseline | 0.012216 |
| Adjusted plus distance | 0.011917 |

`results/cv/cv_summary.json` reports these values under `question_mean_mse`. The two comparisons in `distance_gains` share 2,000 paired bootstrap draws of questions within folds. Adding distance reduced MSE by 0.000082 for the entropy baseline and 0.000299 for the adjusted baseline. Both 95% intervals include zero. Per-position predictions are in `results/cv/oof_predictions.csv`.

### Figure 3 · Embedding distance and influence

The `--distance` command writes `figure3.pdf`, `figure3_points.csv` and `pair_category_summary.json` to `results/categories/`. Each point uses its measured coordinates, so points can overlap. The plot groups operators, formatting and mixed pairs as “Other”. The regression uses all five categories separately.

The standard `src.figures` command writes the entropy and same-prefix plots to `results/figures/`. Its `figure_summary.json` records the selected examples, branch probabilities and answer counts.

### Figure 1 · Next-token entropy

Build [Figure 1](figures/figure1.tex) directly from the recorded measurements with pdfLaTeX, TikZ, `standalone`, Latin Modern and TeX Gyre Heros.

```bash
mkdir -p results/figures
pdflatex -halt-on-error -output-directory=results/figures figures/figure1.tex
```

The example is GSM8K test row 64 (zero-based). The three excerpts show 17 tokens. Shading represents the entropy of the full vocabulary distribution before each token, in nats. At position 124, the entropy was 0.687 nats. Eight of 12 continuations after *many* and ten of 12 after *far* gave valid numerical answers. All 18 gave 300.

To recompute the shading, replay the saved greedy solution on a GPU. The script reads `formal_protocol.json` and `checkpoints/test-64.json` from the formal run. Use `--model-dir` if the local snapshot has moved.

```bash
python -m src.replay --formal-dir results/formal --output-dir results/replay
pdflatex -halt-on-error -output-directory=results/replay -jobname=figure1 \
  '\def\ReplayFile{results/replay/replay_colors.tex}\input{figures/figure1.tex}'
```

Replay checks the generated token IDs, the three sampled positions and their top-three candidates. Entropies and probabilities must agree with the checkpoint to within 0.00001. Replay also checks that the rounded entropies, candidate pair and distance match the printed example. The outputs are `token_entropy.csv` for all 211 reasoning positions, `verified.json` and `replay_colors.tex`. Branch counts and influence come from the original continuations. Replay does not sample new ones.

## Pilot and prompt comparison

To reproduce the development checks, use a GPU for the two pilot runs and a CPU for the split-half diagnostic and calibration export. The original pilot and retest share the 20 training questions.

```bash
RUN_DIR=results/pilot python -m src.pilot --prepared results/prepare
RUN_DIR=results/retest python -m src.pilot --prepared results/prepare --compare-prompt-to results/pilot
python -m src.analysis --pilot-dir results/pilot
RUN_DIR=results/calibration python -m src.annotation --pilot-dir results/pilot
```
