# Heart Disease Stage Prediction

[![CI](https://github.com/michalkudyk/heart-disease-stage-prediction-ml/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/michalkudyk/heart-disease-stage-prediction-ml/actions/workflows/ci.yml)

A reproducible machine learning benchmark for predicting both the **presence** and **severity stage** of heart disease on the [UCI Cleveland clinical dataset](https://archive.ics.uci.edu/dataset/45/heart+disease) (303 records, 13 predictors). It compares six model families (**SVM, Gaussian Naive Bayes, Random Forest, Extra Trees, XGBoost, and MLP**) across direct multiclass classification and a custom two-stage cascade (`TwoStageClf`: binary disease detection followed by severity grading).

[Analysis notebook](notebooks/heart_disease_analysis.ipynb) · [Model searches](reports/models.csv) · [End-to-end results](reports/systems.csv)

## Executive Summary

- **Binary detection is strong; severity grading is the bottleneck.** Detecting disease (`0` vs `>0`) reaches **86.84% Accuracy / 86.76% Macro-F1** with both XGBoost (2.48 s) and MLP (~142–148 s), whereas 5-class flat classification tops out at 56.58% Accuracy (37.06% Balanced Accuracy) due to severe class imbalance.
- **Which 3-class model wins depends on the metric.** After grouping stages into three classes (`0`, `1–2`, `3–4`), a two-stage `MLP + MLP` cascade classifies 57 of 76 held-out records correctly (**75.00% Accuracy**, **68.72% Macro-F1**) — four more than a flat `SVM` (69.74%). However, the flat `SVM` achieves higher **Balanced Accuracy (71.76% vs 67.67%)** because the MLP pair identifies only 6 of 12 severe cases.

*Scope note: This is an educational benchmark on a small historical dataset; grouped stage names are project conventions and have no validated clinical interpretation.*

## Data and evaluation

The [UCI Heart Disease dataset, Cleveland subset](https://archive.ics.uci.edu/dataset/45/heart+disease) contains **303 records and 13 predictors**. Four values are missing in `ca` and two in `thal`. The original target `num` has 164 / 55 / 36 / 35 / 13 observations in classes 0 through 4. A constant prediction of 0 would already classify 54.1% of the full dataset correctly.

| Original labels | Grouped label | Records | Test records |
|---|---|---:|---:|
| 0 | 0 · Healthy | 164 | 41 |
| 1–2 | 1 · Mild–Moderate | 91 | 23 |
| 3–4 | 2 · Severe | 48 | 12 |

Grouping adjacent positive labels increases support for the rarest categories while sacrificing resolution. The five-class and three-class tasks answer different questions, so a score increase across them cannot establish a better model.

![Original class counts](reports/figures/original.png)
![Grouped class counts](reports/figures/aggregated.png)

1. Split once with stratification on the original labels, 75/25 and seed 42. Keep the same 227 training and 76 test rows for every comparison.
2. Tune SVM, Gaussian Naive Bayes, Random Forest, Extra Trees, XGBoost and MLP with five-fold grid search on training data. Each pipeline fits median imputation and scaling within each fold. Numeric category codes are retained for comparability with the original work.
3. Select hyperparameters by balanced accuracy (mean class recall). Refit on training data and report accuracy, balanced accuracy and macro-F1 (mean class F1) on the holdout.

## Two-stage architecture

```mermaid
flowchart LR
    X[13 predictors] --> G{Stage 1 · Disease present?}
    G -->|No| H[0 · Healthy]
    G -->|Yes| S{Stage 2 · Severity}
    S --> M[1 · Mild–Moderate]
    S --> V[2 · Severe]
```

Stage 1 learns from all 227 training rows. Stage 2 learns from the 104 positive rows only. A negative decision ends the prediction, so Stage 2 cannot recover a missed case. To isolate severity errors, `evaluate_stage2_on_true_sick` bypasses the gate on all 35 known positives in the holdout. The grouped MLP gets 26 of these 35 correct (74.29%). End-to-end scores below include all 76 rows.

## Results

The tables highlight the original experiments. The rerun supplies end-to-end balanced accuracy and macro-F1, which the original report omitted. Training times here come from the original runs and include search and refit. CSV files contain local timings in seconds. Hardware, worker count and library versions affect timings and some fitted models.

### Flat baselines and binary detection

| Task | Model | Accuracy | Balanced accuracy | Macro-F1 | Original training |
|---|---|---:|---:|---:|---:|
| Five classes | SVM | 56.58% | 37.06% | 35.13% | 1.54 s |
| Binary, 0 vs >0 | XGBoost | 86.84% | 86.76% | 86.76% | 2.48 s |
| Binary, 0 vs >0 | MLP | 86.84% | 86.76% | 86.76% | ~142–148 s |
| Three classes | SVM | 69.74% | **71.76%** | 64.74% | 1.45 s |

### Three-class systems

| Stage 1 | Stage 2 | Accuracy | Balanced accuracy | Macro-F1 | Original training |
|---|---|---:|---:|---:|---:|
| MLP | MLP | **75.00%** | 67.67% | **68.72%** | 221.63 s |
| MLP | SVM | 71.05% | 69.97% | 63.55% | 148.09 s |
| Random Forest | MLP | 71.05% | 64.60% | 65.70% | 174.88 s |
| SVM | SVM | 67.11% | 66.89% | 60.05% | 3.49 s |

![Binary XGBoost confusion matrix](reports/figures/binary.png)
![End-to-end MLP pair confusion matrix](reports/figures/system.png)

### Feature selection

The original ablation retained nine predictors with absolute Pearson correlation above 0.2 with the **original training labels**. It excluded `trestbps`, `chol`, `fbs` and `restecg`. The matrix below describes predictor relationships across the dataset. The filter uses only training rows.

| Three-class comparison | All 13 features | Selected 9 |
|---|---:|---:|
| Highest system accuracy | 75.00% (MLP + MLP) | 68.42% (Naive Bayes + Extra Trees) |
| Flat SVM balanced accuracy | 71.76% | 68.34% |

A linear filter can discard predictors useful through interactions or nonlinear effects. This experiment is consistent with that explanation. It does not isolate a causal feature effect. The subset was fixed before cross-validation to reproduce the academic protocol, so inner validation labels influenced selection. For new experiments, insert `CorrelationSelector(threshold=0.2)` before imputation in a scikit-learn pipeline and pass the entire pipeline to `GridSearchCV`. Each fold learns its own column list from its training rows and applies that list unchanged to validation rows. The published scores retain the original protocol.

![Feature correlation matrix](reports/figures/correlation.png)

## Key Findings & Engineering Trade-offs

- **Equal class weight** favors the flat SVM here. The MLP pair gains four correct predictions overall but assigns half the severe cases to the middle group.
- **Training cost** favors XGBoost for the binary task. It tied the MLP on all three reported metrics. Among the highlighted pairs, SVM + SVM was fastest, although the flat SVM beat it on all three metrics.
- **Uncertainty** remains high. One severe record changes severe-class recall by 8.33 percentage points. Rankings are exploratory because multiple configurations were compared on the same holdout. Repeated nested cross-validation and independent validation would give a stronger assessment.

## Quick Start

Tested on Linux with Python 3.12 and CPU-only XGBoost. Experiments and figure generation fetch UCI data over the network. The synthetic tests run offline.

```bash
uv sync
uv run pytest -q
uv run ruff check .
uv run python scripts/run_experiments.py --quick
uv run python scripts/run_experiments.py --jobs 4
uv run python scripts/generate_figures.py
```

[uv](https://docs.astral.sh/uv/) uses the Python 3.12 pin and installs the project dependencies and development tools from `uv.lock`. CI checks the lockfile, runs Ruff and executes the offline tests on pushes and pull requests to `main`.

For a pip setup, activate a Python 3.12 virtual environment and run `python -m pip install -r requirements.txt`. Run the tests and scripts above without the `uv run` prefix. Install Ruff separately if needed.

During the full rerun, some MLP fits on the reduced feature set reached the 2,000-iteration limit before convergence. The original limit was retained for comparability.

Quick mode tests one candidate per family with five folds and writes to `reports/quick/`. The full run replaces the two tracked CSVs. Identical stage fits are reused across pairs and system training time sums both component searches. The figure script independently refits the original winning configurations. Open the notebook in a Jupyter-compatible editor with the virtual environment selected.

## Project Structure

| Path | Purpose |
|---|---|
| `src/data.py` | UCI loading, split, label mapping and feature selection |
| `src/models.py`, `src/manager.py` | Fresh pipelines, grids, tuning, timing and scoring |
| `src/two_stage.py` | Routing and isolated severity evaluation |
| `src/visualization.py` | PNG rendering |
| `scripts/`, `tests/` | Reproduction commands and offline checks |
| `notebooks/`, `reports/figures/` | Walkthrough and saved charts |
| `reports/models.csv` | Component scores as fractions, fit parameters and timings. Classes denotes the parent task for Stage 2. |
| `reports/systems.csv` | End-to-end scores as percentages and training times |

## Academic Context / Attribution

This repository builds on a team academic project. **Michał Kudyk** refactored the code into reusable modules, tested the implementation and documented the experiments for this portfolio edition. Data is fetched from the [UCI Machine Learning Repository](https://doi.org/10.24432/C52P4X).

## License

The code is available under the [MIT License](LICENSE). The UCI dataset is distributed separately.
