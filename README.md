# Token embedding distance and numerical answer divergence

This experiment forces competing next tokens at high-entropy positions in Qwen2.5-1.5B-Instruct solutions to GSM8K problems. It measures how often numerical answers disagree across branches after subtracting the average disagreement within branches.

## Environment and inputs

Run from the repository root on Linux with Python 3.12. The original run used one A100-SXM4-80GB, BF16 inference, FP32 probability calculations and NumPy 2.5.5 for analysis. On a cluster, use a compute allocation. Only the generation stages require a CUDA GPU.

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
RUN_DIR=results/categories python -m src.score --pair-category-dir results/score
RUN_DIR=results/diagnostics python -m src.diagnostics --score-dir results/score
RUN_DIR=results/figures python -m src.figures --score-dir results/score
```

Each stage writes its own JSON summary. The original run yielded 315 sampled A/B positions, 133 usable positions on 75 questions and 63 usable three-branch positions on 44 questions. The adjusted distance coefficient was −0.02770. The mean same-prefix difference (farther minus nearer) was −0.00736. Adding distance to the adjusted baseline reduced five-fold MSE by 0.00029947. The figures directory contains both PDF plots and the two selected cases in `figure_summary.json`.

## Pilot and prompt comparison

To reproduce the development checks, use a GPU for the two pilot runs and a CPU for the split-half diagnostic and calibration export. The original pilot and retest share the 20 training questions.

```bash
RUN_DIR=results/pilot python -m src.pilot --prepared results/prepare
RUN_DIR=results/retest python -m src.pilot --prepared results/prepare --compare-prompt-to results/pilot
python -m src.analysis --pilot-dir results/pilot
RUN_DIR=results/calibration python -m src.annotation --pilot-dir results/pilot
```
