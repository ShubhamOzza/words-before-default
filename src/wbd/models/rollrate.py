"""Step 5: roll-rate model on real LendingClub hardship-plan loans - does the stated hardship reason
predict who rolls to serious delinquency / charge-off, beyond payment and credit data?

PRE-REGISTERED DESIGN (committed to git before the first run on this data; v2, December 2020 data):
Population and outcome: see wbd.data.hardship_outcomes - fixed 12-month outcome (31+ days past due
         within 12 months of the plan start and never cured), final status from the December 2020 file.
Split:   out-of-time. Train = plans started Jan 2017 - Jun 2018; TEST = Jul 2018 - Mar 2019 (the most
         recent plans whose 12-month window closes before COVID); STRESS = Apr 2019 - Feb 2020 (window
         runs into COVID; scored by the same models; reported separately, never the headline).
HEADLINE (fixed in advance): population "delinquent" (past due at plan start, disaster-relief plans
         excluded), logistic regression and LightGBM, +REASON (our 6 hardship types) vs BASE on TEST.
         Everything else (population "all", 9 LendingClub reasons, subsets, STRESS) is secondary.
Models:  logistic regression and LightGBM, each fitted twice:
           BASE    = servicing state at plan start + origination credit file
           +REASON = BASE + stated hardship reason, as our extractor's hardship_type
Tuning:  Optuna (TPE, seeded) on LightGBM, 5-fold CV inside the training period with whole start-months
         kept together (GroupKFold), so same-month shocks (e.g. the 2017 hurricanes) never sit on both
         sides of a fold. Each feature set gets the same tuning budget. TEST and STRESS are never tuned on.
Calibration: Platt and isotonic maps fitted on the out-of-fold training predictions, applied to TEST.
Lift:    paired bootstrap CI of AUC(+REASON) - AUC(BASE) on the same loans.
v1 (superseded): March 2019 snapshot, outcome = status 6-26 months after the plan (immature: 1,129
         loans then 31-120 days late were later charged off, 196 paid off), train 2017 / test 2018.

Usage: python -m wbd.models.rollrate [--trials 40]
"""
from __future__ import annotations

import argparse
import json

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from wbd.config import PROCESSED, ROOT, SEED
from wbd.models.replication import ks, paired_bootstrap

DATA = PROCESSED / "lc_hardship.parquet"
REPORTS = ROOT / "reports"
TEST_FROM = pd.Timestamp("2018-07-01")

NUM = ["dpd_at_start", "months_on_book", "months_left", "balance_frac", "last_pay_to_instalment",
       "plan_pay_to_instalment", "term", "loan_amnt", "int_rate", "installment", "annual_inc", "dti", "fico",
       "revol_util", "revol_bal", "open_acc", "total_acc", "delinq_2yrs", "inq_last_6mths", "pub_rec",
       "mort_acc", "income_to_instalment"]
CAT = ["status_at_start", "grade", "emp_length", "home_ownership", "verification_status", "purpose",
       "application_type"]
LOG = ["annual_inc", "revol_bal", "loan_amnt", "installment", "income_to_instalment"]
FEATURES = {"BASE": (NUM, CAT), "+REASON": (NUM, CAT + ["hardship_type"]),
            "+REASON_LC9": (NUM, CAT + ["reason_lc"])}


def load() -> pd.DataFrame:
    df = pd.read_parquet(DATA)
    df["dti"] = df["dti"].where(df["dti"].between(0, 100))          # 999 = missing code
    for c in LOG:
        df[c] = np.log1p(df[c].clip(lower=0))
    for c in CAT + ["hardship_type", "reason_lc"]:
        df[c] = df[c].fillna("missing").astype("category")
    df["month"] = df["start"].dt.to_period("M").astype(str)
    return df


def ece(y, p, bins: int = 10) -> float:
    """Expected calibration error: weighted gap between predicted and observed bad rate per decile."""
    q = pd.qcut(p, bins, labels=False, duplicates="drop")
    g = pd.DataFrame({"y": y, "p": p, "q": q}).groupby("q")
    return float((g.size() / len(y) * (g["y"].mean() - g["p"].mean()).abs()).sum())


def metrics(y, p) -> dict:
    return {"auc": round(roc_auc_score(y, p), 4), "ks": round(ks(y, p), 4), "brier": round(brier_score_loss(y, p), 4),
            "log_loss": round(log_loss(y, np.clip(p, 1e-6, 1 - 1e-6)), 4), "ece": round(ece(y, p), 4)}


def lr_model(num, cat):
    pre = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=20), cat)])
    return make_pipeline(pre, LogisticRegression(C=0.5, max_iter=5000))


def gbm(params: dict) -> lgb.LGBMClassifier:
    return lgb.LGBMClassifier(**params, random_state=SEED, verbose=-1)


def oof(make, X, y, groups) -> np.ndarray:
    p = np.zeros(len(y))
    for a, b in GroupKFold(5).split(X, y, groups):
        p[b] = make().fit(X.iloc[a], y[a]).predict_proba(X.iloc[b])[:, 1]
    return p


def tune(X, y, groups, trials: int) -> tuple[dict, float]:
    def objective(t):
        params = {"n_estimators": t.suggest_int("n_estimators", 100, 800, step=50),
                  "learning_rate": t.suggest_float("learning_rate", 0.01, 0.1, log=True),
                  "num_leaves": t.suggest_int("num_leaves", 4, 48),
                  "min_child_samples": t.suggest_int("min_child_samples", 20, 200),
                  "subsample": t.suggest_float("subsample", 0.6, 1.0), "subsample_freq": 1,
                  "colsample_bytree": t.suggest_float("colsample_bytree", 0.4, 1.0),
                  "reg_lambda": t.suggest_float("reg_lambda", 1e-3, 10, log=True)}
        return roc_auc_score(y, oof(lambda: gbm(params), X, y, groups))
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(objective, n_trials=trials)
    return {**study.best_params, "subsample_freq": 1}, study.best_value


def calibrators(y_oof, p_oof):
    logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))  # noqa: E731
    platt = LogisticRegression().fit(logit(p_oof).reshape(-1, 1), y_oof)
    iso = IsotonicRegression(out_of_bounds="clip").fit(p_oof, y_oof)
    return {"platt": lambda p: platt.predict_proba(logit(p).reshape(-1, 1))[:, 1], "isotonic": iso.predict}


def deciles(y, p) -> list[float]:
    q = pd.qcut(p, 10, labels=False, duplicates="drop")
    return pd.Series(y).groupby(q).mean().round(3).tolist()


def lift_table(y, preds_set: dict, masks: dict) -> dict:
    out = {}
    for m in ("LR", "GBM"):
        for sub, k in masks.items():
            for new in ("+REASON", "+REASON_LC9"):
                pb, pn = preds_set[f"{m} BASE"][k], preds_set[f"{m} {new}"][k]
                lo, hi, p_le0 = paired_bootstrap(y[k], pb, pn)
                d = roc_auc_score(y[k], pn) - roc_auc_score(y[k], pb)
                out[f"{m} {new} | {sub}"] = {"n": int(k.sum()), "delta_auc": round(d, 4),
                                             "ci95": [round(lo, 4), round(hi, 4)], "share_le0": round(p_le0, 3)}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=40)
    ap.add_argument("--population", choices=["delinquent", "all"], default="delinquent",
                    help="delinquent = already past due at plan start, disaster-relief plans excluded "
                         "(the collections roll-rate population; headline analysis)")
    a = ap.parse_args(argv)
    df = load()
    if a.population == "delinquent":
        # 2017 was dominated by proactive hurricane relief to current borrowers; the collections question
        # is about borrowers who are already late and asking for help
        df = df[(df["dpd_at_start"] > 0) & (df["reason_lc"] != "NATURAL_DISASTER")].reset_index(drop=True)
        for c in ("hardship_type", "reason_lc"):
            df[c] = df[c].cat.remove_unused_categories()
    clean = df[df["cohort"] == "clean"]
    tr = clean[clean["start"] < TEST_FROM].reset_index(drop=True)
    te = clean[clean["start"] >= TEST_FROM].reset_index(drop=True)
    st = df[df["cohort"] == "covid_overlap"].reset_index(drop=True)
    sets = {"test": te, "stress": st}
    ys = {k: v["bad"].to_numpy() for k, v in sets.items()}
    ytr = tr["bad"].to_numpy()
    print(f"[{a.population}] train Jan17-Jun18: {len(tr):,} (bad {ytr.mean():.3f}) | TEST Jul18-Mar19: {len(te):,} "
          f"(bad {ys['test'].mean():.3f}) | STRESS Apr19-Feb20: {len(st):,} (bad {ys['stress'].mean():.3f})")

    res = {"population": a.population, "n_train": len(tr), "bad_train": round(ytr.mean(), 4),
           **{f"n_{k}": len(v) for k, v in sets.items()}, **{f"bad_{k}": round(ys[k].mean(), 4) for k in sets}}
    preds = {k: {} for k in sets}
    for name, (num, cat) in FEATURES.items():
        cols = num + cat
        lr = lr_model(num, cat).fit(tr[cols], ytr)
        params, cv_auc = tune(tr[cols], ytr, tr["month"], a.trials)
        p_oof = oof(lambda: gbm(params), tr[cols], ytr, tr["month"])
        model = gbm(params).fit(tr[cols], ytr)
        cal = calibrators(ytr, p_oof)
        for k, d in sets.items():
            preds[k][f"LR {name}"] = lr.predict_proba(d[cols])[:, 1]
            preds[k][f"GBM {name}"] = p = model.predict_proba(d[cols])[:, 1]
            res[f"{k} LR {name}"] = metrics(ys[k], preds[k][f"LR {name}"])
            r = {**metrics(ys[k], p), "cv_auc_train": round(cv_auc, 4), "params": params,
                 "decile_bad_rate": deciles(ys[k], p)}
            for c, f in cal.items():
                r[f"calibrated_{c}"] = metrics(ys[k], f(p))
            if name == "+REASON" and k == "test":
                imp = pd.Series(model.booster_.feature_importance("gain"), index=cols)
                r["gain_share_top10"] = (imp / imp.sum()).sort_values(ascending=False).head(10).round(3).to_dict()
            res[f"{k} GBM {name}"] = r
        print(f"[{name}] TEST LR AUC {res[f'test LR {name}']['auc']:.4f} | GBM {res[f'test GBM {name}']['auc']:.4f} "
              f"(train CV {cv_auc:.4f}) ECE {res[f'test GBM {name}']['ece']:.3f} -> Platt "
              f"{res[f'test GBM {name}']['calibrated_platt']['ece']:.3f} | STRESS LR "
              f"{res[f'stress LR {name}']['auc']:.4f} GBM {res[f'stress GBM {name}']['auc']:.4f}")

    masks_te = {"TEST": np.ones(len(te), bool), "TEST 16+ days late at start": (te["dpd_at_start"] >= 16).to_numpy()}
    if a.population == "all":
        masks_te["TEST excl. disaster plans"] = (te["reason_lc"] != "NATURAL_DISASTER").to_numpy()
        masks_te["TEST already late at start"] = (te["dpd_at_start"] > 0).to_numpy()
    res["lift"] = {**lift_table(ys["test"], preds["test"], masks_te),
                   **lift_table(ys["stress"], preds["stress"], {"STRESS": np.ones(len(st), bool)})}
    print(pd.DataFrame(res["lift"]).T.to_string())
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / f"rollrate_results_{a.population}.json").write_text(json.dumps(res, indent=2, default=str))
    for k, d in sets.items():
        pd.DataFrame({"id": d["id"], "bad": ys[k], **preds[k]}).to_parquet(
            PROCESSED / f"rollrate_{k}_preds_{a.population}.parquet", index=False)
    print(f"saved reports/rollrate_results_{a.population}.json")


if __name__ == "__main__":
    main()
