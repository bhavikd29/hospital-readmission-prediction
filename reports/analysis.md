# Predicting 30-Day Hospital Readmission: A Complexity-Ladder Study

*A depth study on the UCI Diabetes 130-US hospitals dataset (1999–2008). The goal was
not a leaderboard score but an argument: at each rung of a five-model ladder, report not
just a metric but **what changed and why**, in terms of the data's properties.*

---

## Executive summary

I built a deliberate complexity ladder — majority-class baseline → logistic regression →
decision tree → random forest → gradient boosting — to predict whether a diabetic patient
is readmitted within 30 days (a ~9% minority class). The project set out to argue the
familiar tension: *black-box models outperform transparent ones, so hospitals face an
accuracy-vs-interpretability dilemma.*

**The data did not support that premise.** Three structurally different model classes —
additive-linear (LR), bagged deep trees (random forest), and sequentially-boosted trees
(XGBoost) — all converge at **PR-AUC ≈ 0.17**. XGBoost, the best model, beats logistic
regression by **+0.0164 PR-AUC (~1.6 cross-validation fold-standard-deviations)**, and SHAP
shows it reasons *the same way* LR does. The plateau across model families points to an
**information ceiling in the features**, not a capability ceiling in the models. The
recommendation is to deploy **logistic regression** — not because transparency is virtuous,
but because there is essentially no accuracy to trade for it.

![The ladder: three model classes plateau; the tree sits near the floor](fig_ladder_prauc.png)

Along the way I made two pre-registered predictions (one failed) and discovered mid-study
that my comparison metric was distorting the results, then re-measured everything. Those
course-corrections — documented as they happened — are the substance of the study.

---

## 1. The problem and why this dataset

The task: binary classification of **early (<30-day) readmission** for ~100,000 diabetic
inpatient encounters (~50 features). "Within 30 days" is the clinically and financially
accountable window (it is what CMS's Hospital Readmissions Reduction Program penalises), so
`<30` is the positive class and `{>30, NO}` the negative — a deliberate choice that also
yields the hard ~9% minority that makes the imbalance analysis substantive.

The dataset was chosen for four properties that stress a model in different ways:
**class imbalance** (~9% positive), **non-random missingness** (some values are missing
*because a clinical decision was made* — a lab test not ordered), **high-cardinality
categoricals** (ICD-9 diagnosis codes, ~700+ distinct values each), and a **presumed
interaction-heavy signal**. That last assumption — that readmission risk lives in
conjunctions of features — is the premise the study set out to exploit. It turned out to be
the premise the study disproved.

**Takeaway:** the target and dataset were chosen to make imbalance, missingness, and
non-linearity *load-bearing*, not incidental.

## 2. Cleaning decisions that mattered

Two cleaning steps were substantive rather than cosmetic.

**Death/hospice removal (label validity).** Several `discharge_disposition_id` codes mean
the patient died or entered hospice. A deceased patient *cannot* be readmitted, so keeping
them corrupts the label — they masquerade as "negatives" but were never eligible to be
positives. I derived the codes from the mapping's description text (not hardcoded IDs) and
removed **2,423 rows (2.4%)**. The evidence the reasoning was right: the "Expired" codes
contained **zero** `<30` cases. The hospice codes were removed separately, on
population-fit grounds (an end-of-life cohort is not the deployment target).

**One encounter per patient (leakage prevention).** The same patient appears in multiple
encounters. If a patient landed in both train and test, a model could memorise the *patient*
rather than learn generalisable signal. Deduplicating to the first encounter per patient cut
99,343 rows to **69,990** — and moved the positive rate from **11.4% to 8.98%**. That shift
is itself a finding: repeat-encounter patients are more readmission-prone, so removing them
lowers the base rate. The two populations genuinely differ.

**Takeaway:** the most important cleaning was domain reasoning about *label validity and
leakage*, not missing-value mechanics.

## 3. The frozen foundation

Every rung is compared on one **stratified 80/20 split** (`random_state=42`; 55,992 train /
13,998 test) and one **preprocessing pipeline**, both built once and reused. This is the
precondition for a fair comparison: if each model saw differently-prepared data, differences
in the reported metrics would reflect the pipeline, not the model. Preprocessing —
scaling, one-hot encoding (42 → 201 features), and rare-category grouping — lives *inside* an
sklearn `Pipeline`, so under cross-validation it is re-fit on each training fold only. Fitting
a scaler or encoder once on all of the training data before CV leaks information across folds
and inflates scores; it is the most common subtle leak in tabular ML, and the pipeline design
prevents it structurally.

**Takeaway:** one split, one pipeline, transforms inside CV — comparability and leak-safety
by construction.

## 4. Rung 1 — the baseline and the accuracy trap

A `most_frequent` dummy ("always predict *not readmitted*") scores **91.0% accuracy** while
catching **zero** of 1,257 at-risk patients. High accuracy, total failure at the actual task.
Worse, its macro-F1 (0.4765) is *below* a random stratified baseline (0.5056): **accuracy
ranks the do-nothing model above random guessing.** This is the concrete justification for
using macro-F1 and per-class recall rather than accuracy throughout — and, later, PR-AUC.

**Takeaway:** at a 9% base rate, accuracy cannot distinguish a useless model from a good one.

## 5. Rung 2 — logistic regression and a flat grid

Logistic regression (`class_weight="balanced"`, tuning `C` by cross-validation on train)
scored macro-F1 **0.505** at the default threshold. The revealing result was the tuning
curve: macro-F1 was **flat across four orders of magnitude of `C`** (0.4935 → 0.4987). A flat
regularisation grid means the model is *not* regularisation-limited — it has hit the ceiling
of what a linear, additive model can represent. LR fits 201 independent weights and cannot
express a conjunction like "young **and** many medications **and** several prior visits." If
the signal were interaction-driven, this is exactly the model that should fail. Whether it
"failed" is the question the rest of the ladder answers.

**Takeaway:** a flat hyperparameter grid is evidence the bottleneck is the *model class*,
not the tuning.

## 6. Rung 3 — the tree, and a depth paradox

The decision tree is the first model that can represent interactions (a split within a split
*is* a conjunction). Grown unconstrained, it memorised the training set: **train macro-F1 =
1.000, test = 0.528, a 0.472 gap**, at depth 66 with 8,298 leaves. Textbook overfitting.

The counterintuitive part: grid-searching `max_depth` and `min_samples_leaf` **selected the
unconstrained tree** — cross-validated score rose monotonically with depth. Constraining depth
*closed the train-test gap but lowered the test score*. In bias-variance terms, shallow trees
are low-variance but too high-bias (they underfit to ~0.46); the deep tree's variance is
punishing but its lower bias wins on this metric. A single tree's ceiling (~0.53 macro-F1) sits
barely above LR — which motivated averaging many trees next.

The interpretability price is worth stating now: a **depth-4 tree, readable as a handful of
rules, scores macro-F1 0.438 — below chance.** The transparent model a clinician could recite
is useless; the tree that performs is 66 levels deep and unreadable.

**Takeaway:** on this data, depth-limiting reduced overfitting *without* improving
generalisation — and the readable version of the tree has no signal.

## 7. Rung 4 — the turning point

Here I made a pre-registered prediction *before fitting*: a random forest averages many deep
trees to cut variance while keeping low bias, so it **should clear the tree's 0.528 test
macro-F1**. If not, the variance explanation is wrong.

**It failed.** At the default 0.5 threshold the balanced forest scored macro-F1 **0.484** and
collapsed to near-majority prediction — recall **0.008** (10 of 1,257 caught). Stated plainly,
the prediction was falsified.

But the failure was instructive. Investigating *why*, I compared the forest and tree at the
**probability** level, threshold aside: the forest's **PR-AUC was 0.165 versus the tree's
0.097** (the base-rate floor is 0.090). The forest ranks patients far better; the tree's
ranking is near-random. The 0.5-threshold collapse was a **calibration artifact** — averaging
pulls predicted probabilities toward the 9% base rate, so at a 0.5 cutoff almost nothing
crosses. Variance reduction *did* work, at the ranking level. The default threshold was hiding
it.

**Takeaway:** comparing imbalanced models at a fixed 0.5 threshold confounds a model's
*capability* with its probability *calibration* — and the forest exposed it.

## 8. The metric correction — fixing the instrument mid-study

This was not planned. Rung 4 revealed that my primary comparison metric (macro-F1 at 0.5) was
distorting the ladder, so before adding the final model I re-measured **every** prior rung with
threshold-free metrics. **PR-AUC became the primary metric** (threshold-free, minority-focused;
a useless ranker scores ≈ the base rate). For a deployment-facing number I also selected a
decision threshold `t*` **honestly — on out-of-fold training predictions** (`cross_val_predict`),
never on test. (In-sample probabilities from a model with train macro-F1 = 1.0 are contaminated;
tuning `t*` on test would be leakage.)

The re-measurement **reordered the ladder**:

![Fixing the metric reordered the ladder](fig_metric_reorder.png)

The decision tree fell from **#1 by macro-F1@0.5 to #3 by PR-AUC**, sitting on the base-rate
floor — its apparent "win" was a calibration artifact of coarse probabilities that happened to
land a passable 0.5 cut. Logistic regression, mediocre at 0.5, rose to **#1**. The model that
looked best under the flawed metric was near-useless as a ranker; the model that looked
mediocre was the strongest.

**Takeaway:** the measurement, not only the models, needed auditing. Fix the instrument, *then*
take the reading.

## 9. Rung 5 — XGBoost as a hypothesis test

For the final rung I pre-registered a genuinely uncertain prediction. Boosting reduces *bias*
(sequential error-correction) where bagging reduces *variance*; it usually wins on tabular data.
But the forest — 500 interaction-capable trees — had **not** beaten additive LR (0.165 vs
0.168), which is weak evidence the exploitable signal is **largely additive**, leaving boosting
little extra to find.

XGBoost (`scale_pos_weight = 10.136`, the same imbalance ratio held constant across all rungs)
scored test **PR-AUC 0.185** — it *did* clear LR's 0.168, by **+0.0164**. But the gap is only
~1.6× the CV fold standard deviation (0.010): a modest, probably-real edge, **not** a decisive
win. Calling it "boosting won" would overstate it.

The `max_depth` sweep was run as a **hypothesis test about the data**, not just tuning — depth
is a proxy for how much interaction the model needs:

![Shallow trees win: evidence the signal is largely additive](fig_xgb_depth.png)

**Shallow wins; deeper is monotonically worse** (depth 3 best, depth 10 the worst). The model
needs only low-order structure; modelling higher-order interactions *hurts*. This independently
confirms why the deep-tree forest never beat additive LR: there is little interaction to exploit.

**Takeaway:** the depth sweep points at the *data* — the signal is largely additive.

## 10. The plateau

Pull the threads together and the headline is not "which model won." It is that **LR (0.168),
random forest (0.165), and XGBoost (0.185) — three structurally different model classes —
converge at PR-AUC ≈ 0.17**, while the decision tree sits near the 0.090 floor. When additive,
bagged, and boosted models all agree within noise, the binding constraint is almost certainly
the **information in the features**, not the capability of the models. The data, not the model
class, is the ceiling.

## 11. Phase 6 — the interpretability argument, tested

With the ladder honest, I tested the founding premise directly — steelmanning the black box
before judging it.

**Logistic regression's coefficients** are directionally sensible on the core signals: more
prior inpatient visits raise risk (+0.21), discharge-to-home lowers it (−0.59), longer stays
and more diagnoses raise it. One honest caveat: the *largest-magnitude* coefficients are rare
one-hot administrative categories, likely unstable, and magnitudes across scaled-numeric and
0/1 one-hot features are not directly comparable. LR is **auditable** more than bedside-readable
— but it is not transparently *wrong*.

**SHAP on XGBoost** (TreeExplainer, 3,000-row test sample) gives the black box its best defence.
The global effects are clinically coherent, and an individual patient's explanation is concrete:

![SHAP global feature effects](shap_beeswarm.png)

![One patient's explanation](shap_waterfall_patient.png)

For the highest-risk patient, XGBoost's answer to "why flagged?" is legible: many prior
inpatient visits (+0.86 log-odds), transfer to another hospital (+0.79), a psychiatric
specialty (+0.23), not discharged home (+0.21).

**The convergence test decides the argument.** Every top-SHAP feature pushes risk in the *same
direction* as its sign in LR's coefficients. XGBoost is doing **approximately what LR does** —
same features, same directions — exactly as the additive-signal finding predicted. It is not
finding structurally different (interaction) signal; it is doing the same additive thing
marginally better.

This reframes "interpretability" into **three tiers, not one spectrum**:

| model | PR-AUC | transparency type | clinician-readable? |
|---|---|---|---|
| depth-4 tree | 0.097 | natively-readable rules | **yes — and useless** (on the floor) |
| logistic regression | 0.168 | 201 signed coefficients | **auditable**, not bedside-readable |
| XGBoost | 0.185 | opaque + SHAP post-hoc | **explainable**, not transparent |

*Natively-readable*, *auditable-linear*, and *opaque-but-explainable* are three different
things. Conflating "has an explanation" with "is transparent" is the naive version of this
whole debate.

**Takeaway:** SHAP shows the black box reasons like the transparent model — at a fraction of
the transparency, for +0.016 PR-AUC.

## 12. Conclusion and recommendation

**Deploy logistic regression.** Not on principle — because the evidence shows there is
essentially no accuracy to sacrifice (macro-F1 at a tuned threshold: XGBoost 0.576, LR 0.574),
the black box reasons the same way, and LR is simpler to deploy, audit, monitor for drift, and
defend to a regulator, where every input's contribution is a signed number rather than a
post-hoc approximation.

**The honest counter-case, not strawmanned:** +0.0164 PR-AUC is not nothing. At a hospital
network scoring hundreds of thousands of discharges, a small PR-AUC gain can mean a non-trivial
count of additional at-risk patients correctly prioritised — *if* intervention capacity exists
to act on them — and SHAP is a genuine per-patient explanation, not a fig leaf. The
recommendation is contextual: at *this* margin, on *this* problem, opacity does not clear the
deployment bar.

## 13. Limitations

- **The founding premise was not supported.** The study was built to exploit interaction-heavy
  signal; the data proved largely additive. The project became a study of *why the data limits
  the models* rather than of interaction modelling.
- **PR-AUC ≈ 0.185 is a weak model in absolute terms.** This is not a deployable system. It is
  an analysis of a ceiling, and any deployment claim should be read in that light.
- **Single dataset, single split, no external or temporal validation.** Nothing here tests
  transfer to another hospital system or a later time period.
- **Cross-model feature-importance comparison is qualitative.** XGBoost uses gain-based
  importance; the tree and forest use impurity; SHAP is a third basis. Rankings agree in
  *direction*, but their magnitudes are not on one scale.
- **LR's coefficient ranking is partly an artifact.** Only the eight numeric features were
  standardised; the 193 one-hot features are 0/1, so magnitude comparison mixes scales, and the
  largest coefficients are rare categories that want regularisation and monitoring.
- **"Imbalance handling held constant" is consistency of intent, not identical math.**
  `class_weight="balanced"` and XGBoost's `scale_pos_weight` encode the same ~10.1 ratio through
  different mechanisms; they are comparable in purpose, not line-for-line equivalent.

---

*Full method, decision-by-decision reasoning, and every intermediate number live in the two
notebooks (`notebooks/01_exploration.ipynb`, `notebooks/02_interpretability.ipynb`) and the
reusable modules in `src/`. This document is the argument; the notebooks are the evidence.*
