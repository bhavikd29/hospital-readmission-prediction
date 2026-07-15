"""
Reusable, leak-safe preprocessing transformations for the readmission study.

Everything here is meant to be applied *identically* to train and test data via
this module (not baked into notebook cells), so the five model rungs are compared
on data prepared exactly the same way. See devlog Entry 003 for the rationale.

First inhabitant: group_diagnosis — collapse raw ICD-9 codes into clinical buckets.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder


class RareCategoryGrouper(BaseEstimator, TransformerMixin):
    """Collapse infrequent categories in named columns into a single 'Other'.

    For each column in `columns`, `fit` records the set of category values that
    occur at least `threshold` times **in the data it is fit on**; `transform`
    keeps those and maps every other value (including values never seen during
    fit) to `other_label`.

    WHY THIS MUST BE FIT ON TRAIN ONLY (leak-safety): deciding "which categories
    are common" reads the data's *distribution*. If we derived the kept-list from
    the full dataset (train + test), the transform would encode information about
    the test rows — a leak. So the kept-list is learned from train and applied
    unchanged to test; a specialty that appears only in test (or is rare in train)
    lands in 'Other'. Contrast the earlier static maps ("?" -> "Unknown"), which
    learned nothing from the data and were therefore safe to apply pre-split.

    Because it implements fit/transform, it lives INSIDE the Pipeline, so during
    cross-validation the kept-list is re-derived on each training fold only —
    never using the held-out fold. Returns a DataFrame (column names preserved)
    so a downstream ColumnTransformer can still select columns by name.
    """

    def __init__(self, columns, threshold=100, other_label="Other"):
        # Store params exactly as passed (no mutation) so sklearn clone() works.
        self.columns = columns
        self.threshold = threshold
        self.other_label = other_label

    def fit(self, X, y=None):
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.kept_ = {}
        for col in self.columns:
            counts = X[col].value_counts()
            self.kept_[col] = set(counts[counts >= self.threshold].index)
        return self

    def transform(self, X):
        X = X.copy()  # never mutate the caller's frame
        for col in self.columns:
            keep = self.kept_[col]
            # values in keep stay; everything else -> other_label
            X[col] = X[col].where(X[col].isin(keep), self.other_label)
        return X

    def get_feature_names_out(self, input_features=None):
        # Column-preserving: this transform only remaps VALUES, never adds or
        # drops columns, so output names == input names. Implementing this lets
        # a downstream Pipeline chain get_feature_names_out() end-to-end.
        if input_features is not None:
            return np.asarray(input_features, dtype=object)
        return np.asarray(self.feature_names_in_, dtype=object)


def group_diagnosis(code):
    """Map a single raw ICD-9 diagnosis code to one clinical bucket.

    ICD-9 codes come in three shapes in this dataset:
      - numeric-looking strings ("250.83", "428", "786.05")
      - V codes ("V45") and E codes ("E880")  -> supplementary / external cause
      - missing, encoded here as NaN or the literal "?"

    Returns one of 9 buckets:
      Diabetes, Circulatory, Respiratory, Digestive, Injury, Musculoskeletal,
      Genitourinary, Neoplasms, Other.
    """
    # --- Step 3: handle missing / non-numeric FIRST ----------------------------
    # This ordering is the whole point: V/E/missing values cannot survive a
    # float() parse, so we must dispatch them BEFORE any numeric comparison.
    # If we parsed first, "V45" or "?" would raise and we'd have to catch it
    # anyway — handling them up front keeps the intent explicit.
    if pd.isna(code):
        return "Other"
    code = str(code).strip()
    if code == "?" or code == "":
        return "Other"
    if code.startswith("V") or code.startswith("E"):
        return "Other"

    # --- Step 4/5: parse to a number for range checks --------------------------
    # int(float(code)) takes the 3-digit "category" part of the ICD-9 code
    # (e.g. "250.83" -> 250.83 -> 250), which is what all the ranges are keyed on.
    # The try/except is a defensive fallback: the guards above SHOULD have caught
    # every non-numeric case, but if some malformed value slips through we route
    # it to "Other" rather than letting the whole apply() crash. Cheap insurance.
    try:
        icd = int(float(code))
    except (ValueError, TypeError):
        return "Other"

    # --- Step 4: Diabetes pulled out BEFORE the numeric ranges -----------------
    # 250 sits inside the 240-279 endocrine block, which is not one of our named
    # ranges and would otherwise fall through to "Other". We deliberately extract
    # it first so diabetes gets its own bucket. Precedence matters: this check
    # must come before the range ladder below.
    if icd == 250:
        return "Diabetes"

    # --- Step 6: ICD-9 range -> bucket (approved definitions) ------------------
    # The lone codes (785/786/787/788) are "symptoms involving <system>" and are
    # folded into their parent body system on purpose (a modeling choice).
    if (390 <= icd <= 459) or icd == 785:
        return "Circulatory"
    if (460 <= icd <= 519) or icd == 786:
        return "Respiratory"
    if (520 <= icd <= 579) or icd == 787:
        return "Digestive"
    if 800 <= icd <= 999:
        return "Injury"
    if 710 <= icd <= 739:
        return "Musculoskeletal"
    if (580 <= icd <= 629) or icd == 788:
        return "Genitourinary"
    if 140 <= icd <= 239:
        return "Neoplasms"

    # Step 6: anything else (incl. Diabetes-adjacent endocrine, mental, nervous)
    return "Other"


def recode_missing_categories(df):
    """Re-encode 'missing' in four categorical columns as an explicit category.

    LEAK-SAFETY (the important part): every remap below is a STATIC map from a
    fixed input value to a fixed output string. It does NOT look at the data's
    distribution, fit any statistic, or learn anything from the rows. Because
    the mapping would be identical whether computed on the train set, the test
    set, or the whole frame, applying it *before* the train/test split leaks no
    information. This is the opposite of learned transforms (scaling, statistical
    imputation, frequency/target encoding), which estimate parameters from the
    data and therefore MUST be fit on train only, after the split. Static vs.
    learned is the line that decides what may run pre-split.

    Returns a COPY. We never mutate the caller's dataframe in place: reproducible
    pipelines depend on inputs staying unchanged, and silent in-place mutation
    makes results depend on how many times / in what order a cell was run (the
    exact out-of-order-execution hazard from devlog Entry 003). Copying costs a
    little memory and buys deterministic, re-runnable behaviour.
    """
    df = df.copy()

    # a. A1Cresult: the HbA1c test result. Missing here is true NaN (pandas
    #    auto-converted the raw "None"), so we fillna(); .replace("?") is a
    #    defensive no-op in case a "?" ever appears. "not_ordered" makes the
    #    absence its own category — the test not being ordered is a clinical
    #    decision (missing-not-at-random), i.e. signal, not a hole to impute.
    df["A1Cresult"] = df["A1Cresult"].fillna("not_ordered").replace("?", "not_ordered")

    # b. max_glu_serum: the glucose serum test. Same story and same rationale
    #    as A1Cresult — missing is NaN, and absence = "test not ordered" = signal.
    df["max_glu_serum"] = df["max_glu_serum"].fillna("not_ordered").replace("?", "not_ordered")

    # c. race: missing is the literal "?". We map it to "Unknown" and DO NOT
    #    impute — imputing a protected attribute is statistically dubious and
    #    ethically inappropriate; unknown stays unknown. (Note: an existing
    #    "Other" race category already exists and is left untouched — "Unknown"
    #    is deliberately distinct from "Other".)
    df["race"] = df["race"].replace("?", "Unknown")

    # d. medical_specialty: missing is the literal "?". Map to "Unknown". This
    #    column is high-cardinality (71 values); rare-specialty grouping is a
    #    SEPARATE step at the encoding stage — intentionally NOT done here.
    df["medical_specialty"] = df["medical_specialty"].replace("?", "Unknown")

    return df


# Columns removed from the feature matrix X. Each is dropped for a specific
# reason — see make_X_y's docstring. Kept as a module-level constant so the
# exact leak/id set is auditable in one place.
DROP_FROM_X = [
    "readmitted_binary",  # a. the target itself
    "readmitted",         # b. TARGET LEAKAGE: the 3-way answer in string form
    "encounter_id",       # c. row identifier (noise; time/order proxy)
    "patient_nbr",        # d. patient identifier (not a clinical feature)
    "diag_1",             # e. raw diagnosis, superseded by diag_1_grouped
    "diag_2",             # e. raw diagnosis, superseded by diag_2_grouped
    "diag_3",             # e. raw diagnosis, superseded by diag_3_grouped
    # f. zero-variance columns: exactly one distinct value ('No') across every
    #    row, so they carry NO information — no model can split on them and no
    #    coefficient can be non-zero. Removed as structural non-features (NOT
    #    weak-feature selection). Names were discovered dynamically (nunique==1)
    #    and committed here explicitly so the feature set stays reproducible even
    #    if the data changes. See devlog Entry 014.
    "examide",
    "citoglipton",
    "glimepiride-pioglitazone",
]


def make_X_y(df):
    """Split the cleaned frame into feature matrix X and target vector y.

    y = readmitted_binary (the 0/1 label).

    X = every column EXCEPT DROP_FROM_X. The drops, and WHY each is dangerous
    or useless as a feature:

      a. readmitted_binary   — it IS the target; keeping it is circular.
      b. readmitted (3-way)  — *** TARGET LEAKAGE, the single most dangerous
         column in the frame. *** It is literally the answer in string form
         ('<30'/'>30'/'NO'); readmitted_binary was derived from it. We kept it
         only for EDA reference. If it stayed in X, any model would trivially
         "predict" the target from it and post fake-perfect scores. Columns
         retained "for reference" are a classic leak vector — this is exactly
         why we drop it explicitly and loudly.
      c. encounter_id        — a per-row identifier: pure noise, and because ids
         are roughly time-ordered it can act as a covert proxy for time/ordering.
      d. patient_nbr         — a patient identifier, not a clinical measurement.
      e. diag_1/2/3 (raw)    — superseded by diag_*_grouped. Keeping both would
         feed the same information at two granularities (redundant, and the raw
         ~700-level version is the un-modelable one we grouped away).

    Returns (X, y). Does not copy X beyond what .drop already produces.
    """
    y = df["readmitted_binary"]
    X = df.drop(columns=DROP_FROM_X)
    return X, y


def split_data(X, y, test_size=0.20, random_state=42):
    """Produce the ONE frozen train/test split all five model rungs reuse.

    Uses sklearn.train_test_split with:
      - test_size=0.20      : 80/20 train/test.
      - stratify=y          : preserve the positive-class rate on BOTH sides.
      - random_state=42     : fixed & recorded so every rung sees identical data;
                              without a fixed seed the five models would train and
                              be tested on different rows, and "same problem,
                              different model" would be false.
      - shuffle=True        : rows are shuffled before splitting (required for
                              stratify, and avoids any residual ordering effect).

    WHY stratify matters *specifically at ~9% positives*: with such a small
    minority, a plain random split can, by chance, land noticeably different
    positive rates in train vs test (the rarer the class, the higher the
    sampling variance of its proportion). That would make the test set's
    difficulty arbitrary — a model could look better or worse purely because its
    test set happened to be richer or poorer in positives. Stratifying forces
    both sides to ~8.98% positives, so the score reflects the model, not a lucky
    or unlucky draw. It also guarantees enough positives land in the test set to
    estimate minority-class recall at all.

    Returns X_train, X_test, y_train, y_test.
    """
    from sklearn.model_selection import train_test_split

    return train_test_split(
        X, y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
        shuffle=True,
    )


# Genuine numeric features: counts and durations, where magnitude is meaningful.
# The *_id columns are integer-CODED categoricals (labels, not magnitudes) and are
# handled as categorical instead — see devlog Entry 016.
NUMERIC_COLS = [
    "time_in_hospital",
    "num_lab_procedures",
    "num_procedures",
    "num_medications",
    "number_outpatient",
    "number_emergency",
    "number_inpatient",
    "number_diagnoses",
]

# Columns whose rare levels get collapsed to "Other" before one-hot.
RARE_GROUP_COLS = ["medical_specialty"]


def build_preprocessor(X, rare_threshold=100):
    """The ONE encoding pipeline reused by all five model rungs.

    Deliberately not per-model-optimal — it must be FAIR to all five so the
    comparison stays honest:
      - StandardScaler on numerics : required by logistic regression, and a no-op
        for trees (they're invariant to monotonic rescaling), so it costs trees
        nothing.
      - OneHotEncoder on categoricals: required by LR, harmless for trees.

    Structure = Pipeline([rare-grouper, ColumnTransformer]). Putting BOTH the
    rare-grouper and the scaler/encoder inside a Pipeline is the key leak-safety
    move: during cross-validation the whole thing is re-fit on each training fold
    only, never on the held-out fold. Fitting the encoder/scaler once on all of
    X_train and THEN running CV would leak information across folds and inflate
    CV scores — the most common subtle leak in tabular ML.

    OneHotEncoder options:
      - handle_unknown="ignore": a category present in a validation/test fold but
        unseen in the training fold must NOT crash — it is encoded as all-zeros.
      - drop=None (keep every level): we do NOT drop_first. Regularised LR handles
        the resulting collinearity fine, and keeping all levels makes cross-model
        feature-importance comparison cleaner (every category has its own column).
    """
    numeric = [c for c in NUMERIC_COLS if c in X.columns]
    categorical = [c for c in X.columns if c not in numeric]

    column_transformer = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore", drop=None,
                                  sparse_output=False), categorical),
        ]
    )

    return Pipeline(
        steps=[
            ("rare", RareCategoryGrouper(columns=RARE_GROUP_COLS,
                                         threshold=rare_threshold)),
            ("prep", column_transformer),
        ]
    )
