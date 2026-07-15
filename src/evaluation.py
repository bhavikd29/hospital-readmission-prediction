"""
Shared evaluation harness — every model rung calls this so all five are measured
IDENTICALLY. Keeping evaluation in one place is what makes the cross-rung
comparison fair: differences in reported numbers reflect the models, not
differences in how they were scored.
"""

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import StratifiedKFold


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


def evaluate_model(estimator, X_test, y_test, model_name, results_store=None):
    """Evaluate a fitted estimator/pipeline on the test set and print a report.

    Returns a flat metrics dict (easy to drop into a DataFrame later). If
    `results_store` (a list) is passed, the dict is appended to it — automatic
    assembly of the cross-rung table WITHOUT hidden global state: the caller owns
    and can see the list, and can reset it by making a new one.
    """
    y_pred = estimator.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average="macro")
    # output_dict lets us pull per-class numbers programmatically.
    report = classification_report(y_test, y_pred, digits=4,
                                   zero_division=0, output_dict=True)
    cm = confusion_matrix(y_test, y_pred)

    # human-readable print
    print(f"================= {model_name} =================")
    print(f"accuracy : {accuracy:.4f}")
    print(f"macro-F1 : {macro_f1:.4f}   <- primary metric")
    print(classification_report(y_test, y_pred, digits=4, zero_division=0))
    print("confusion matrix  [rows = true 0/1 | cols = pred 0/1]:")
    print(cm)
    print()

    metrics = {
        "model": model_name,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "precision_0": report["0"]["precision"],
        "recall_0": report["0"]["recall"],
        "f1_0": report["0"]["f1-score"],
        "precision_1": report["1"]["precision"],
        "recall_1": report["1"]["recall"],
        "f1_1": report["1"]["f1-score"],
        "confusion_matrix": cm,
    }

    if results_store is not None:
        results_store.append(metrics)

    return metrics
