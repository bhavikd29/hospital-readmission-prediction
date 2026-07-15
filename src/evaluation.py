"""
Shared evaluation harness — every model rung calls this so all five are measured
IDENTICALLY. Keeping evaluation in one place is what makes the cross-rung
comparison fair: differences in reported numbers reflect the models, not
differences in how they were scored.
"""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
    average_precision_score,
    roc_auc_score,
    recall_score,
    precision_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict


# The one CV scheme used for all tuning. StratifiedKFold (not plain KFold)
# because at ~9% positives, plain KFold can hand back folds with materially
# different positive rates purely by chance — injecting variance into the CV
# score that has nothing to do with the model. Stratifying holds each fold's
# positive rate at ~9%, so fold-to-fold variation reflects the model, not the
# luck of the split. shuffle=True + fixed seed makes the folds reproducible.
def make_cv(n_splits=5, random_state=42):
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)


# The primary metric, as an sklearn scorer string, used everywhere (GridSearchCV,
# cross_val_score). macro-F1 averages the per-class F1 with equal weight, so the
# 9% minority class counts as much as the majority — the opposite of accuracy.
MACRO_F1 = "f1_macro"


# ---------------------------------------------------------------------------
# METRIC POLICY (revised after rung 4). Comparing imbalanced models at a fixed
# 0.5 threshold confounds model capability with probability calibration (rung 4:
# the forest ranked far better than the tree yet scored worse at 0.5). So:
#   PRIMARY metric       = PR-AUC (average precision): threshold-free and
#                          minority-focused. A useless ranker scores ~ the base
#                          rate (~0.09 here), which is the real "floor".
#   SECONDARY (deploy)   = macro-F1 at a tuned threshold t*, where t* is chosen
#                          on TRAIN via out-of-fold CV (see select_threshold).
#   ROC-AUC              = reported for reference (threshold-free, but less
#                          sensitive than PR-AUC under heavy imbalance).
#   macro-F1 @ 0.5       = kept for continuity with the earlier rungs.
# ---------------------------------------------------------------------------


def select_threshold(estimator, X_train, y_train, cv=None, thresholds=None):
    """Pick the macro-F1-optimal decision threshold HONESTLY, from train only.

    Uses cross_val_predict(method="predict_proba"): each training row gets a
    probability from a model fit on the OTHER folds — a row the model did not see
    when it was scored. That out-of-fold probability is the only honest basis for
    threshold selection.

    WHY NOT predict on train directly: in-sample probabilities are contaminated by
    memorisation. The depth-66 tree scores train macro-F1 = 1.0, so its in-sample
    probabilities are ~perfect and any t* read off them is meaningless. WHY NOT
    tune on TEST: that is leakage — the threshold would be fit to the test set and
    the reported score would be optimistic (exactly the trap rung 4b avoided by
    tuning on train, and that this function now enforces).

    Returns (t_star, oof_macro_f1_at_t_star), or (None, None) if the estimator's
    probabilities are degenerate (constant), for which no threshold is meaningful
    (e.g. a most_frequent dummy).
    """
    if cv is None:
        cv = make_cv()
    if thresholds is None:
        thresholds = np.arange(0.01, 1.00, 0.01)

    oof = cross_val_predict(estimator, X_train, y_train, cv=cv,
                            method="predict_proba")[:, 1]
    # Degenerate (constant) probabilities -> no meaningful threshold exists.
    if np.unique(np.round(oof, 8)).size <= 1:
        return None, None

    f1s = [f1_score(y_train, (oof >= t).astype(int), average="macro") for t in thresholds]
    best = int(np.argmax(f1s))
    return float(thresholds[best]), float(f1s[best])


def evaluate_model(estimator, X_test, y_test, model_name, results_store=None,
                   threshold=None):
    """Evaluate a fitted estimator/pipeline on the test set and print a report.

    Reports (adding, not replacing, the original outputs):
      - macro-F1 @ 0.5      : the default-threshold score, kept for continuity.
      - PR-AUC              : PRIMARY metric (threshold-free, minority-focused).
      - ROC-AUC             : threshold-free, for reference.
      - macro-F1 @ t*       : if `threshold` is given, the deployment-facing score
                              at that tuned threshold (t* should come from
                              select_threshold on TRAIN — never from test).
      - confusion matrix / recall / precision AT t* (if threshold given).

    Returns a flat metrics dict (easy to drop into a DataFrame). If `results_store`
    (a list) is passed, the dict is appended — automatic table assembly WITHOUT
    hidden global state: the caller owns the list.
    """
    y_pred = estimator.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average="macro")  # @ 0.5
    report = classification_report(y_test, y_pred, digits=4,
                                   zero_division=0, output_dict=True)
    cm = confusion_matrix(y_test, y_pred)

    # Threshold-free ranking metrics (need probabilities).
    pr_auc = roc_auc = None
    proba = None
    if hasattr(estimator, "predict_proba"):
        proba = estimator.predict_proba(X_test)[:, 1]
        pr_auc = average_precision_score(y_test, proba)
        roc_auc = roc_auc_score(y_test, proba)

    # Tuned-threshold metrics (only if a threshold is supplied AND we have probs).
    macro_f1_t = recall_1_t = precision_1_t = None
    cm_t = None
    if threshold is not None and proba is not None:
        pred_t = (proba >= threshold).astype(int)
        macro_f1_t = f1_score(y_test, pred_t, average="macro")
        recall_1_t = recall_score(y_test, pred_t, zero_division=0)
        precision_1_t = precision_score(y_test, pred_t, zero_division=0)
        cm_t = confusion_matrix(y_test, pred_t)

    # human-readable print
    print(f"================= {model_name} =================")
    print(f"accuracy      : {accuracy:.4f}")
    print(f"macro-F1 @0.5 : {macro_f1:.4f}")
    print(f"PR-AUC        : {pr_auc:.4f}   <- PRIMARY (threshold-free)"
          if pr_auc is not None else "PR-AUC        : n/a (no predict_proba)")
    print(f"ROC-AUC       : {roc_auc:.4f}   (reference)"
          if roc_auc is not None else "ROC-AUC       : n/a")
    if threshold is not None and macro_f1_t is not None:
        tp = int(cm_t[1, 1]); fn = int(cm_t[1, 0]); fp = int(cm_t[0, 1])
        print(f"t* (train-CV) : {threshold:.2f}")
        print(f"macro-F1 @t*  : {macro_f1_t:.4f}   <- deployment metric")
        print(f"  @t*: caught {tp}/{tp + fn} (recall {recall_1_t:.3f}), "
              f"{fp} false alarms (precision {precision_1_t:.3f})")
        print("confusion matrix @ t*  [rows = true 0/1 | cols = pred 0/1]:")
        print(cm_t)
    else:
        print("t*            : N/A (no meaningful threshold, e.g. dummy)")
        print("confusion matrix @ 0.5  [rows = true 0/1 | cols = pred 0/1]:")
        print(cm)
    print()

    metrics = {
        "model": model_name,
        "accuracy": accuracy,
        "macro_f1": macro_f1,          # @ 0.5
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "threshold": threshold,
        "macro_f1_t": macro_f1_t,
        "recall_1_t": recall_1_t,
        "precision_1_t": precision_1_t,
        "precision_0": report["0"]["precision"],
        "recall_0": report["0"]["recall"],
        "f1_0": report["0"]["f1-score"],
        "precision_1": report["1"]["precision"],
        "recall_1": report["1"]["recall"],
        "f1_1": report["1"]["f1-score"],
        "confusion_matrix": cm,
        "confusion_matrix_t": cm_t,
    }

    if results_store is not None:
        results_store.append(metrics)

    return metrics
