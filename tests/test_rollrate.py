import numpy as np
import pandas as pd

from wbd.data import hardship_outcomes as H
from wbd.models import rollrate as R


def _raw():
    base = {"loan_amnt": 10000, "term": " 36 months", "int_rate": "12.5%", "installment": 330.0, "grade": "B",
            "sub_grade": "B2", "emp_length": "5 years", "home_ownership": "RENT", "annual_inc": 60000.0,
            "verification_status": "Verified", "purpose": "debt_consolidation", "dti": 20.0, "delinq_2yrs": 0,
            "fico_range_low": 680, "fico_range_high": 684, "inq_last_6mths": 1, "open_acc": 10, "pub_rec": 0,
            "revol_bal": 5000, "revol_util": "50%", "total_acc": 20, "mort_acc": 0, "application_type": "Individual",
            "hardship_dpd": 20, "hardship_loan_status": "Late (16-30 days)", "hardship_amount": 80.0,
            "hardship_payoff_balance_amount": 6000.0, "hardship_last_payment_amount": 330.0,
            "issue_d": "Jan-2016", "addr_state": "TX", "zip_code": "750xx"}
    rows = [
        {**base, "id": 1, "hardship_reason": "UNEMPLOYMENT", "hardship_start_date": "Jul-2017", "loan_status": "Charged Off"},
        {**base, "id": 2, "hardship_reason": "MEDICAL", "hardship_start_date": "Aug-2018", "loan_status": "Current"},
        {**base, "id": 3, "hardship_reason": "MEDICAL", "hardship_start_date": "Dec-2018", "loan_status": "Current"},
        {**base, "id": 4, "hardship_reason": None, "hardship_start_date": None, "loan_status": "Charged Off"},
        {**base, "id": 5, "hardship_reason": "DIVORCE", "hardship_start_date": "Mar-2017",
         "loan_status": "Does not meet the credit policy. Status:Charged Off"},
    ]
    return pd.DataFrame(rows)


def _new(old):
    """December-2020 file: plan 1 overwritten by a COVID plan; final statuses and last payments."""
    new = old.copy()
    new.loc[new["id"] == 1, ["hardship_reason", "hardship_start_date"]] = ["INCOMECURT", "May-2020"]
    new["loan_status"] = ["Charged Off", "Charged Off", "Current", "Charged Off", "Fully Paid"]
    new["last_pymnt_d"] = ["Mar-2018", "Feb-2020", "Nov-2020", "Jan-2017", "Jun-2019"]
    extra = {**old.iloc[0].to_dict(), "id": 6, "hardship_reason": "UNEMPLOYED", "hardship_start_date": "Oct-2019",
             "loan_status": "Late (31-120 days)", "last_pymnt_d": "Oct-2020"}
    return pd.concat([new, pd.DataFrame([extra])], ignore_index=True)


def test_build_recovers_overwritten_plans_and_uses_fixed_horizon():
    old = _raw()
    old.loc[old["id"] == 2, "hardship_start_date"] = "Aug-2018"
    d = H.build(old.drop(columns=["loan_status"]), _new(old)).set_index("id")
    # 1: plan from OLD although NEW shows a 2020 COVID plan; 3: plan Dec-2018 now inside the clean window;
    # 4: no hardship plan (dropped); 5: odd status in OLD but a usable final status in NEW (kept);
    # 6: Oct-2019 plan known only from NEW -> stress cohort
    assert sorted(d.index) == ["1", "2", "3", "5", "6"]
    assert d.loc["5", "bad"] == 0 and d.loc["5", "hardship_type"] == "family_event"
    assert d.loc["1", "reason_lc"] == "UNEMPLOYMENT" and d.loc["1", "hardship_type"] == "job_loss"
    assert d.loc["1", "bad"] == 1                     # last payment Mar-2018, 8 months after a Jul-2017 start
    assert d.loc["2", "bad"] == 0                     # charged off, but stopped paying 18 months after the start
    assert d.loc["3", "bad"] == 0                     # current
    assert d.loc["6", "cohort"] == "covid_overlap" and d.loc["6", "reason_lc"] == "UNEMPLOYMENT"
    assert d.loc["6", "bad"] == 0                     # last payment 12 months in: outside the 11-month cut-off
    assert set(d.loc[["1", "2", "3", "5"], "cohort"]) == {"clean"}
    r = d.loc["1"]
    assert r["months_on_book"] == 18 and r["months_left"] == 18 and abs(r["balance_frac"] - 0.6) < 1e-9
    assert r["fico"] == 682 and r["int_rate"] == 12.5


def test_unmapped_reason_raises():
    import pytest
    old = _raw()
    old.loc[0, "hardship_reason"] = "SOMETHING_NEW"
    with pytest.raises(ValueError):
        H.plans(old, H.FIRST_START, H.CLEAN_LAST_START)


def test_every_new_code_is_a_renaming_of_a_mapped_reason():
    assert set(H.RENAME.values()) <= set(H.REASON_TO_TYPE)


def test_every_lendingclub_reason_maps_to_schema_type():
    from wbd.features import hardship_schema as hs
    assert set(H.REASON_TO_TYPE.values()) <= set(hs.HARDSHIP_TYPES)


def test_ece_zero_when_calibrated_and_positive_when_not():
    rng = np.random.default_rng(0)
    p = rng.uniform(0.05, 0.95, 20000)
    y = (rng.random(20000) < p).astype(int)
    assert R.ece(y, p) < 0.02
    assert R.ece(y, np.clip(p + 0.2, 0, 1)) > 0.15


def test_withhold_merges_only_sensitive_reasons():
    from wbd.analysis.rollrate_fairness import withhold
    d = pd.DataFrame({"reason_lc": ["DIVORCE", "DISABILITY", "MEDICAL", "FAMILY_DEATH", "UNEMPLOYMENT"],
                      "hardship_type": pd.Categorical(["family_event", "medical", "medical", "family_event", "job_loss"])})
    assert withhold(d).astype(str).tolist() == ["withheld", "withheld", "medical", "withheld", "job_loss"]
