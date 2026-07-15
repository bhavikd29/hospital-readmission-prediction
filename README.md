# Hospital Readmission Prediction — A Classical ML Depth Study

Predicting whether a diabetic patient will be readmitted to hospital **within 30 days**
of discharge, using the UCI *Diabetes 130-US hospitals (1999–2008)* dataset
(~100k encounters, ~50 features).

This is a **depth study**, not a leaderboard chase. The deliverable is a written
analysis. The method is a deliberate *complexity ladder* on the same problem:

1. Trivial / majority-class baseline
2. Logistic regression
3. Decision tree
4. Random forest
5. Gradient boosting

At each rung we report not just a metric but **what changed and why**, explained in
terms of the data's properties (class imbalance, non-random missingness,
high-cardinality ICD-9 diagnosis codes, non-linear/interaction-heavy signal).

The spine of the write-up is the **interpretability-vs-accuracy tradeoff** between
transparent models and black-box performers.

**Scope:** strictly classical tabular ML. No deep learning / neural networks.

## Dataset

- Source: UCI Machine Learning Repository — "Diabetes 130-US hospitals for years 1999-2008"
- Download it into `data/raw/` (the folder is gitignored; see that step in the devlog).

## Project layout

```
data/raw/         untouched dataset as downloaded (gitignored)
data/processed/   cleaned/encoded outputs we generate (gitignored)
notebooks/        exploratory work (EDA, sanity checks)
src/              reusable code (preprocessing, evaluation, model helpers)
results/          metrics, confusion matrices, figures
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
