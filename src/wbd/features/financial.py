"""Financial / credit-file features for the LendingClub replication (no text)."""
from __future__ import annotations

import numpy as np
import pandas as pd

NUMERIC = [
    "loan_amnt", "int_rate", "installment", "sub_grade_num", "emp_years", "log_annual_inc",
    "dti", "delinq_2yrs", "fico", "inq_last_6mths", "open_acc", "pub_rec", "log_revol_bal",
    "revol_util", "total_acc", "credit_hist_months", "term_60", "pti",
]
CATEGORICAL = ["home_ownership", "verification_status", "purpose"]


def _num(s: pd.Series) -> pd.Series:
    if s.dtype == object or str(s.dtype) == "string":
        s = s.astype(str).str.replace("%", "", regex=False).str.strip()
    return pd.to_numeric(s, errors="coerce")


def build_financial(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    out["loan_amnt"] = _num(df["loan_amnt"])
    out["int_rate"] = _num(df["int_rate"])
    out["installment"] = _num(df["installment"])
    grade_order = {g: i for i, g in enumerate(f"{l}{n}" for l in "ABCDEFG" for n in range(1, 6))}
    out["sub_grade_num"] = df["sub_grade"].map(grade_order)
    emp = df["emp_length"].astype(str).str.replace("< 1", "0", regex=False).str.extract(r"(\d+)")[0]
    out["emp_years"] = pd.to_numeric(emp, errors="coerce")
    inc = _num(df["annual_inc"])
    out["log_annual_inc"] = np.log1p(inc)
    out["dti"] = _num(df["dti"])
    out["delinq_2yrs"] = _num(df["delinq_2yrs"])
    out["fico"] = (_num(df["fico_range_low"]) + _num(df["fico_range_high"])) / 2
    out["inq_last_6mths"] = _num(df["inq_last_6mths"])
    out["open_acc"] = _num(df["open_acc"])
    out["pub_rec"] = _num(df["pub_rec"])
    out["log_revol_bal"] = np.log1p(_num(df["revol_bal"]))
    out["revol_util"] = _num(df["revol_util"])
    out["total_acc"] = _num(df["total_acc"])
    ecl = pd.to_datetime(df["earliest_cr_line"], format="%b-%Y", errors="coerce")
    out["credit_hist_months"] = (df["issue_d"] - ecl).dt.days / 30.44
    out["term_60"] = df["term"].astype(str).str.contains("60").astype(int)
    out["pti"] = out["installment"] * 12 / inc.replace(0, np.nan)  # payment-to-income
    for c in CATEGORICAL:
        out[c] = df[c].astype(str).fillna("NA")
    return out
