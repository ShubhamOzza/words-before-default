"""Fairness / compliance check on the Step 5 roll-rate model (delinquent population, pre-registered split).

Question 1 - does the hardship-reason lift depend on sensitive reasons?
  DIVORCE and FAMILY_DEATH can reveal marital status (an ECOA / Reg B prohibited basis; Reg B 1002.2(m)
  covers collection procedures). DISABILITY is a health signal. We refit with those three reasons
  WITHHELD (merged into one 'withheld' level) and compare the AUC lift over BASE with the full +REASON model.

Question 2 - is the model fair across reason groups?
  For every reason group on TEST: n, observed bad rate, mean predicted risk without and with the reason,
  calibration gap (mean predicted - observed) and within-group AUC. A reason that raises predicted risk is
  only acceptable under the project's supportive-only rule (a hardship signal may route an account to MORE
  help - a plan, a pause, a human agent - never to harsher treatment).

Same train / TEST / STRESS split and LR + GBM setup as wbd.models.rollrate (GBM reuses the tuned
parameters saved in reports/rollrate_results_delinquent.json; it is not re-tuned on TEST).

Usage: python -m wbd.analysis.rollrate_fairness
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from wbd.models import rollrate as R
from wbd.models.replication import paired_bootstrap

SENSITIVE = ["DIVORCE", "FAMILY_DEATH", "DISABILITY"]


def withhold(df: pd.DataFrame) -> pd.Series:
    """hardship_type with the sensitive reasons merged into one 'withheld' level."""
    t = df["hardship_type"].astype(str).where(~df["reason_lc"].astype(str).isin(SENSITIVE), "withheld")
    return t.astype("category")


def delinquent(df: pd.DataFrame) -> pd.DataFrame:
    """The pre-registered headline population (same filter as rollrate.main)."""
    d = df[(df["dpd_at_start"] > 0) & (df["reason_lc"] != "NATURAL_DISASTER")].reset_index(drop=True)
    for c in ("hardship_type", "reason_lc"):
        d[c] = d[c].cat.remove_unused_categories()
    return d


def group_table(d: pd.DataFrame, y, p_base, p_reason, p_withheld, by: pd.Series) -> list[dict]:
    rows = []
    for g in list(pd.unique(by)) + ["SENSITIVE (all three)", "ALL"]:
        k = (by.isin(SENSITIVE) if g == "SENSITIVE (all three)" else
             np.ones(len(by), bool) if g == "ALL" else by == g)
        k = np.asarray(k)
        yy = y[k]
        both = 0 < yy.mean() < 1 and k.sum() >= 100
        rows.append({"group": str(g), "n": int(k.sum()), "bad_rate": round(float(yy.mean()), 3),
                     "pred_base": round(float(p_base[k].mean()), 3),
                     "pred_reason": round(float(p_reason[k].mean()), 3),
                     "pred_withheld": round(float(p_withheld[k].mean()), 3),
                     "shift_from_reason_pts": round(float((p_reason[k] - p_base[k]).mean()) * 100, 1),
                     "calib_gap_reason_pts": round(float(p_reason[k].mean() - yy.mean()) * 100, 1),
                     "auc_base": round(roc_auc_score(yy, p_base[k]), 3) if both else None,
                     "auc_reason": round(roc_auc_score(yy, p_reason[k]), 3) if both else None})
    return rows


def main() -> None:
    df = delinquent(R.load())
    df["hardship_withheld"] = withhold(df)
    clean = df[df["cohort"] == "clean"]
    tr = clean[clean["start"] < R.TEST_FROM].reset_index(drop=True)
    sets = {"TEST": clean[clean["start"] >= R.TEST_FROM].reset_index(drop=True),
            "STRESS": df[df["cohort"] == "covid_overlap"].reset_index(drop=True)}
    tuned = json.loads((R.REPORTS / "rollrate_results_delinquent.json").read_text())
    variants = {"BASE": (R.NUM, R.CAT, "BASE"),
                "+REASON": (R.NUM, R.CAT + ["hardship_type"], "+REASON"),
                "+REASON_WITHHELD": (R.NUM, R.CAT + ["hardship_withheld"], "+REASON")}
    preds = {k: {} for k in sets}
    for name, (num, cat, params_from) in variants.items():
        cols = num + cat
        lr = R.lr_model(num, cat).fit(tr[cols], tr["bad"])
        gbm = R.gbm(tuned[f"test GBM {params_from}"]["params"]).fit(tr[cols], tr["bad"])
        for k, d in sets.items():
            preds[k][f"LR {name}"] = lr.predict_proba(d[cols])[:, 1]
            preds[k][f"GBM {name}"] = gbm.predict_proba(d[cols])[:, 1]

    res = {"sensitive_reasons": SENSITIVE, "n_train": len(tr),
           "n_sensitive_train": int(tr["reason_lc"].isin(SENSITIVE).sum()), "lift_vs_base": {}, "groups": {}}
    for k, d in sets.items():
        y = d["bad"].to_numpy()
        for m in ("LR", "GBM"):
            for v in ("+REASON", "+REASON_WITHHELD"):
                lo, hi, le0 = paired_bootstrap(y, preds[k][f"{m} BASE"], preds[k][f"{m} {v}"])
                res["lift_vs_base"][f"{k} {m} {v}"] = {
                    "auc": round(roc_auc_score(y, preds[k][f"{m} {v}"]), 4),
                    "delta_auc": round(roc_auc_score(y, preds[k][f"{m} {v}"]) - roc_auc_score(y, preds[k][f"{m} BASE"]), 4),
                    "ci95": [round(lo, 4), round(hi, 4)], "share_le0": round(le0, 3)}
            res["groups"][f"{k} {m}"] = group_table(d, y, preds[k][f"{m} BASE"], preds[k][f"{m} +REASON"],
                                                    preds[k][f"{m} +REASON_WITHHELD"], d["reason_lc"].astype(str))
    print(pd.DataFrame(res["lift_vs_base"]).T.to_string())
    for key in ("TEST LR", "TEST GBM"):
        print(f"\n{key}\n" + pd.DataFrame(res["groups"][key]).to_string(index=False))
    out = R.REPORTS / "rollrate_fairness_delinquent.json"
    out.write_text(json.dumps(res, indent=2))
    print(f"saved {out.relative_to(R.ROOT) if hasattr(R, 'ROOT') else out}")


if __name__ == "__main__":
    main()
