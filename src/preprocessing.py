"""
Reusable, leak-safe preprocessing transformations for the readmission study.

Everything here is meant to be applied *identically* to train and test data via
this module (not baked into notebook cells), so the five model rungs are compared
on data prepared exactly the same way. See devlog Entry 003 for the rationale.

First inhabitant: group_diagnosis — collapse raw ICD-9 codes into clinical buckets.
"""

import pandas as pd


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
