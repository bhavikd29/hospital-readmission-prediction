# Hospital Readmission Prediction — A Complexity-Ladder Depth Study

A model-comparison depth study on **30-day hospital readmission** for diabetic patients,
using the UCI *Diabetes 130-US hospitals (1999–2008)* dataset. The deliverable is an
argument, not a leaderboard score: at each rung of a five-model ladder, report not just a
metric but **what changed and why**, in terms of the data's properties.

## Headline finding

Three structurally different model classes — **additive linear** (logistic regression),
**bagged deep trees** (random forest), and **boosted shallow trees** (XGBoost) — all
converge at **PR-AUC ≈ 0.17**.

- The founding premise (that the signal is **interaction-heavy**) was **not supported**:
  shallow trees beat deep ones, and SHAP explanations of XGBoost agree in direction with
  logistic regression's coefficients — the black box reasons the way the linear model does.
- When additive, bagged, and boosted models all agree within noise, the ceiling is the
  **information in the features, not the capability of the models**.
- **Recommendation: logistic regression.** The best black box (XGBoost) buys only
  **+0.0164 PR-AUC (~1.6 cross-validation fold-standard-deviations)** over LR for full
  opacity — and LR is simpler to deploy, audit, monitor, and defend.

![The ladder: three model classes plateau; the tree sits near the floor](reports/fig_ladder_prauc.png)

## Scope (read this before judging the numbers)

**This is a depth study, not a deployable system.** PR-AUC 0.185 is weak in absolute terms.
The point of the study is explaining **why the data limits the models**, not maximising a
leaderboard number. Two mid-study course corrections — a pre-registered prediction that
**failed** (rung 4) and the discovery that the comparison metric was distorting the ladder
(which forced a re-measurement of every prior rung) — are the substance, not a polished
"XGBoost won" story.

## Results

Target: readmission `<30 days` (positive class ≈ **9%** after cleaning). Primary metric:
**PR-AUC** (threshold-free, minority-focused; base-rate floor ≈ 0.090). `macro-F1@t*` uses a
decision threshold selected on out-of-fold **training** predictions, then applied once to test.

| rung | model | PR-AUC | macro-F1 @ t\* |
|------|-------|:------:|:--------------:|
| 1 | Baseline — most frequent | 0.090 | — |
| 1 | Baseline — stratified | 0.091 | — |
| 2 | Logistic Regression | **0.168** | 0.574 |
| 3 | Decision Tree | 0.097 | 0.528 |
| 4 | Random Forest | 0.165 | 0.572 |
| 5 | XGBoost | **0.185** | **0.576** |

The decision tree ranks **#1 by macro-F1 at a 0.5 threshold but #3 by PR-AUC** (near the
floor) — its apparent lead was a probability-calibration artifact. Logistic regression, the
strongest ranker, is only marginally behind XGBoost.

**Full write-up with figures and reasoning: [`reports/analysis.md`](reports/analysis.md).**

## Project structure

```
src/
  preprocessing.py   # leak-safe pipeline: ICD-9 grouping, missing-as-category,
                     # feature/target split, stratified split, rare-category grouper, encoder
  evaluation.py      # shared harness: PR-AUC / macro-F1, CV config, train-selected threshold
notebooks/
  01_exploration.ipynb      # EDA, cleaning, the frozen split, rungs 1-5, metric retro-fit
  02_interpretability.ipynb # Phase 6: LR coefficients, SHAP on XGBoost, the convergence test
reports/
  analysis.md        # the written argument (~2,500 words)
  *.png              # ladder / metric-reorder / depth-sweep / SHAP figures
data/                # NOT committed — download the dataset here (see below)
```

Everything reusable across the five rungs lives in `src/` (not copy-pasted per notebook), so
each model is trained and evaluated on identically prepared data — the precondition for a
fair comparison.

## Setup and reproduction

The dataset CSVs are **not committed** (re-downloadable, and large). Download from the UCI
repository and place both files in `data/raw/`:

- Source: <https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008>
- Files: `diabetic_data.csv`, `IDS_mapping.csv`

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt      # xgboost needs libomp on macOS: brew install libomp
jupyter notebook notebooks/01_exploration.ipynb   # run top-to-bottom
```

## Data citation

Strack, B., DeShazo, J. P., Gennings, C., Olmo, J. L., Ventura, S., Cios, K. J., &
Clore, J. N. (2014). *Impact of HbA1c Measurement on Hospital Readmission Rates: Analysis of
70,000 Clinical Database Patient Records.* BioMed Research International, 2014. Dataset:
UCI Machine Learning Repository, **CC BY 4.0**.
