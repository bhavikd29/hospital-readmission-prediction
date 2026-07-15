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
