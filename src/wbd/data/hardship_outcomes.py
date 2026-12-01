"""Step 5 data: LendingClub hardship-plan loans with real outcomes (the roll-rate population).

Sources (both public, Kaggle):
  OLD = accepted_2007_to_2018Q4.csv.gz        loan snapshot March 2019
  NEW = Loan_status_2007-2020Q3 (ethon0426)   loan snapshot December 2020 - the newest public
        LendingClub loan file (LendingClub stopped publishing loan data after 2020).
Why both: each loan keeps only ONE hardship record, and ~5-9% of 2017-2019 plans were overwritten
in NEW by the 2020 COVID skip-payment plan. OLD still holds those original plans, so plan details
come from OLD for every plan started up to March 2019 (none are missing from OLD), and the final
outcome comes from NEW (21 extra months of follow-up). Checks behind these choices are in the
handoff file: reason codes in NEW are pure renamings of OLD's; last_pymnt_d never moves after a
charge-off (only recoveries do); the plan-type label was re-coded between files, so it is not used.

Event:   the hardship request = the borrower telling the lender they are struggling, and why.
Outcome: fixed 12-month window for every cohort. bad = the loan ends Charged Off / Default /
         Late (31-120) AND its last payment came within 11 months of the plan start (i.e. it was
         31+ days past due within 12 months and never cured). Validated on 2017 plans against the
         March 2019 snapshot: 97.3% agreement (differences = loans that were late, then cured).
Cohorts: clean          = plans started Jan 2017 - Mar 2019: the 12-month window ends by Mar 2020,
                          before COVID relief changed borrower and servicer behaviour.
         covid_overlap  = plans started Apr 2019 - Feb 2020 (from NEW): the window runs into COVID,
                          and plans later overwritten by a COVID plan cannot be recovered -> used only
                          as a stress test, never as a headline result.
Features (known on the day the plan started - nothing later):
  servicing state at plan start (days past due, status, months on book, balance, last payment,
  plan payment), origination credit file, and the stated hardship reason (LendingClub's coding of
  the borrower's request = the kind of category our text extractor produces from free text).

Usage: python -m wbd.data.hardship_outcomes
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from wbd.config import PROCESSED, RAW

OLD_FILE = RAW / "accepted_2007_to_2018Q4.csv.gz"
NEW_FILE = RAW / "lc_2007_2020q3" / "Loan_status_2007-2020Q3.gzip"   # plain CSV despite the name
OUT = PROCESSED / "lc_hardship.parquet"

FIRST_START, CLEAN_LAST_START = pd.Timestamp("2017-01-01"), pd.Timestamp("2019-03-01")
STRESS_LAST_START = pd.Timestamp("2020-02-01")        # COVID plans begin in March/April 2020
HORIZON_MONTHS, LAG_MONTHS = 12, 1

BAD = {"Charged Off", "Default", "Late (31-120 days)"}
GOOD = {"Current", "Fully Paid", "In Grace Period", "Late (16-30 days)"}

# NEW-file reason codes are renamings of the OLD ones (checked plan by plan); 2 FINANCIAL plans
# have no OLD equivalent -> treated as excessive obligations; FURLOUGH appears only in COVID plans.
RENAME = {"UNEMPLOYED": "UNEMPLOYMENT", "INCOMECURT": "INCOME_CURTAILMENT", "REDCDHOURS": "REDUCED_HOURS",
          "EXCESSOBLI": "EXCESSIVE_OBLIGATIONS", "NATDISAST": "NATURAL_DISASTER", "DEATH": "FAMILY_DEATH",
          "FINANCIAL": "EXCESSIVE_OBLIGATIONS", "FURLOUGH": "UNEMPLOYMENT"}

# LendingClub reason -> our extractor's hardship_type (src/wbd/features/hardship_schema.py)
REASON_TO_TYPE = {
    "UNEMPLOYMENT": "job_loss",
    "INCOME_CURTAILMENT": "reduced_income",
    "REDUCED_HOURS": "reduced_income",
    "MEDICAL": "medical",
    "DISABILITY": "medical",
    "DIVORCE": "family_event",
    "FAMILY_DEATH": "family_event",
    "EXCESSIVE_OBLIGATIONS": "unspecified_hardship",   # struggling, no outside cause named
    "NATURAL_DISASTER": "other",                        # specific cause not in our list
}

ORIGINATION = ["loan_amnt", "term", "int_rate", "installment", "grade", "sub_grade", "emp_length",
               "home_ownership", "annual_inc", "verification_status", "purpose", "dti", "delinq_2yrs",
               "fico_range_low", "fico_range_high", "inq_last_6mths", "open_acc", "pub_rec", "revol_bal",
               "revol_util", "total_acc", "mort_acc", "application_type"]
HARDSHIP = ["hardship_reason", "hardship_start_date", "hardship_dpd", "hardship_loan_status",
            "hardship_amount", "hardship_payoff_balance_amount", "hardship_last_payment_amount"]
ID = ["id", "issue_d", "addr_state", "zip_code"]
OUTCOME = ["id", "loan_status", "last_pymnt_d"]


def _pct(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.astype(str).str.strip().str.rstrip("%"), errors="coerce")


def plans(raw: pd.DataFrame, first: pd.Timestamp, last: pd.Timestamp) -> pd.DataFrame:
    """Hardship plans started in [first, last] with plan-start features (no outcome yet)."""
    d = raw[raw["hardship_reason"].notna()].copy()
    d["id"] = d["id"].astype(str)
    d["start"] = pd.to_datetime(d["hardship_start_date"], format="%b-%Y", errors="coerce")
    d["issue"] = pd.to_datetime(d["issue_d"], format="%b-%Y")
    d = d[d["start"].between(first, last) & d["hardship_loan_status"].ne("Issued")]
    reason = d["hardship_reason"].replace(RENAME)
    term = d["term"].astype(str).str.extract(r"(\d+)")[0].astype(int)
    mob = ((d["start"].dt.year - d["issue"].dt.year) * 12 + d["start"].dt.month - d["issue"].dt.month).clip(lower=0)
    out = pd.DataFrame({"id": d["id"], "start": d["start"], "quarter": d["start"].dt.to_period("Q").astype(str),
                        "reason_lc": reason, "hardship_type": reason.map(REASON_TO_TYPE),
                        "term_months": term, "months_on_book": mob, "months_left": (term - mob).clip(lower=0),
                        "dpd_at_start": d["hardship_dpd"], "status_at_start": d["hardship_loan_status"],
                        "balance_frac": d["hardship_payoff_balance_amount"] / d["loan_amnt"],
                        "last_pay_to_instalment": d["hardship_last_payment_amount"] / d["installment"],
                        "plan_pay_to_instalment": d["hardship_amount"] / d["installment"]})
    for c in ORIGINATION:
        out[c] = d[c]
    out["term"] = term
    out["fico"] = (d["fico_range_low"] + d["fico_range_high"]) / 2
    out["int_rate"], out["revol_util"] = _pct(d["int_rate"]), _pct(d["revol_util"])
    out["income_to_instalment"] = (d["annual_inc"] / 12 / d["installment"]).replace([np.inf, -np.inf], np.nan)
    out["addr_state"], out["zip3"] = d["addr_state"], d["zip_code"].astype(str).str[:3]
    if out["hardship_type"].isna().any():
        raise ValueError(f"unmapped hardship reasons: {sorted(out.loc[out['hardship_type'].isna(), 'reason_lc'].unique())}")
    return out.drop(columns=["fico_range_low", "fico_range_high"]).reset_index(drop=True)


def outcome(p: pd.DataFrame, final: pd.DataFrame) -> pd.DataFrame:
    """Attach the fixed-horizon outcome from the latest snapshot; drop loans with an unusable status."""
    f = final.assign(id=final["id"].astype(str))[["id", "loan_status", "last_pymnt_d"]]
    m = p.merge(f, on="id", how="inner")
    m = m[m["loan_status"].isin(BAD | GOOD)]
    last_pay = pd.to_datetime(m["last_pymnt_d"], format="%b-%Y", errors="coerce")
    cutoff = m["start"] + pd.DateOffset(months=HORIZON_MONTHS - LAG_MONTHS)
    m["bad"] = (m["loan_status"].isin(BAD) & (last_pay.isna() | (last_pay <= cutoff))).astype(int)
    return m.drop(columns=["last_pymnt_d"]).rename(columns={"loan_status": "final_status"})


def build(old: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    clean = plans(old, FIRST_START, CLEAN_LAST_START).assign(cohort="clean")
    stress = plans(new, CLEAN_LAST_START + pd.DateOffset(months=1), STRESS_LAST_START).assign(cohort="covid_overlap")
    stress = stress[~stress["id"].isin(clean["id"])]
    return outcome(pd.concat([clean, stress], ignore_index=True), new).reset_index(drop=True)


def main() -> None:
    old = pd.read_csv(OLD_FILE, usecols=ORIGINATION + HARDSHIP + ID, low_memory=False)
    new = pd.read_csv(NEW_FILE, usecols=list(dict.fromkeys(ORIGINATION + HARDSHIP + ID + OUTCOME)), low_memory=False)
    df = build(old, new)
    df.to_parquet(OUT, index=False)
    print(f"{len(df):,} hardship-plan loans -> {OUT}")
    print(df.groupby(["cohort", "quarter"])["bad"].agg(["size", "mean"]).round(3).to_string())
    print(df[df["cohort"] == "clean"].groupby("hardship_type")["bad"].agg(["size", "mean"]).round(3).to_string())


if __name__ == "__main__":
    main()
