"""Step 8: monitoring - would we notice when the world moves away from what the models were built on?

Two models need watching, and they need different checks:

1. TEXT SIDE (hardship extractor). Labels never arrive on their own, so we watch the INPUTS and the
   OUTPUTS: text length, the hardship / contest / none mix, model confidence, the share of low-confidence
   cases sent to a person. Plus a small monthly audit sample that a person (or the larger teacher model)
   labels, to measure agreement directly.
2. RISK SIDE (roll-rate model). Outcomes do arrive, but 12 months late. We watch score drift (PSI) at once,
   and calibration (predicted vs observed bad rate, ECE) as soon as outcomes mature; a calibration alert
   triggers a RECALIBRATION (refit the probability map on the newest matured loans), an AUC drop triggers
   a model review.

Thresholds were fixed BEFORE the backtests below and are industry conventions, not tuned on these data:
  PSI          < 0.10 stable | 0.10 - 0.25 watch | >= 0.25 act
  rate checks  a key share (e.g. hardship share) outside its reference 99.7% control band (3 sigma,
               binomial, at the current batch size) -> alert
  calibration  ECE > 0.05 or |mean predicted - observed| > 0.05 -> recalibrate
  ranking      AUC more than 0.03 below the validated AUC -> model review (retrain / redevelop)
  escalation   calibration still out of tolerance AFTER a recalibration -> model review

BACKTESTS on real public data (python -m wbd.monitoring.monitor):
  text     reference = complaints received 2018-2019 (pre-COVID, inside the training period),
           monitored quarter by quarter 2020-2023 with the deployed RoBERTa student's scores.
           Note: Step 5b had already found the 2021-2023 drop in hardship share; the backtest asks whether
           the fixed alarms would have caught it, and how early - not whether a drop exists.
  rollrate the Step 5 logistic regression (+REASON, delinquent population) fitted on Jan 2017 - Jun 2018,
           monitored on TEST (Jul 2018 - Mar 2019) and STRESS (Apr 2019 - Feb 2020, outcome window runs
           into COVID). Recalibration: Platt map refitted on the first 3 months of STRESS plans (as if
           their outcomes had matured), evaluated on the remaining STRESS months only.
Evidently (open source) renders the same comparisons as HTML drift reports for reviewers.

Outputs: reports/monitoring/monitoring_backtest.json, reports/monitoring/evidently_*.html,
         reports/figures/fig_monitor_text.png, fig_monitor_calibration.png
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

from wbd.config import PROCESSED, ROOT, SEED

OUT = ROOT / "reports" / "monitoring"
FIG = ROOT / "reports" / "figures"
PSI_WATCH, PSI_ACT = 0.10, 0.25
ECE_MAX, GAP_MAX, AUC_DROP = 0.05, 0.05, 0.03
LOW_CONF = 0.60                     # same threshold the policy uses to send a case to a person
EPS = 1e-4


# ---------------------------------------------------------------- generic checks (used in production too)
def psi(ref, cur, bins: int = 10) -> float:
    """Population stability index of a numeric variable; bins are the reference deciles."""
    ref, cur = np.asarray(ref, float), np.asarray(cur, float)
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / len(ref)
    c = np.histogram(cur, edges)[0] / len(cur)
    return float(np.sum((c - r) * np.log((c + EPS) / (r + EPS))))


def psi_cat(ref, cur) -> float:
    """PSI of a categorical variable (category shares)."""
    r = pd.Series(ref).value_counts(normalize=True)
    c = pd.Series(cur).value_counts(normalize=True)
    keys = r.index.union(c.index)
    r, c = r.reindex(keys, fill_value=0).to_numpy(), c.reindex(keys, fill_value=0).to_numpy()
    return float(np.sum((c - r) * np.log((c + EPS) / (r + EPS))))


def psi_status(v: float) -> str:
    return "act" if v >= PSI_ACT else "watch" if v >= PSI_WATCH else "stable"


def control_band(p_ref: float, n: int, z: float = 3.0) -> tuple[float, float]:
    """3-sigma binomial band for a share measured on a batch of n cases."""
    s = z * np.sqrt(p_ref * (1 - p_ref) / n)
    return p_ref - s, p_ref + s


def ece(y, p, bins: int = 10) -> float:
    q = pd.qcut(p, bins, labels=False, duplicates="drop")
    g = pd.DataFrame({"y": y, "p": p, "q": q}).groupby("q")
    return float((g.size() / len(y) * (g["y"].mean() - g["p"].mean()).abs()).sum())


@dataclass
class Alert:
    check: str
    value: float
    status: str
    rule: str


# reference shares from the 2018-2019 backtest reference (6,015 complaints); a lender would replace these with
# its own go-live month
REFERENCE = {"hardship_share": 0.2612, "low_conf_share": 0.1674, "n": 6015}
MIN_BATCH = 100                     # below this the 3-sigma band is too wide to say anything


def live_summary(records: list[dict]) -> dict:
    """Live check over the signals the API has seen (no text is kept): shares vs the reference band."""
    n = len(records)
    out = {"n": n, "reference": REFERENCE, "min_batch": MIN_BATCH, "checks": {}}
    for key, col in (("hardship_share", "hardship"), ("low_conf_share", "low_conf")):
        share = sum(bool(r[col]) for r in records) / n if n else None
        lo, hi = control_band(REFERENCE[key], max(n, 1))
        status = ("collecting" if n < MIN_BATCH else "alert" if share < lo or share > hi else "ok")
        out["checks"][key] = {"share": share, "band": [max(lo, 0.0), min(hi, 1.0)], "status": status}
    out["specialist_share"] = sum(bool(r["specialist"]) for r in records) / n if n else None
    return out


# ---------------------------------------------------------------- text-side backtest
def text_frame() -> pd.DataFrame:
    s = pd.read_parquet(PROCESSED / "cfpb_student_scores.parquet")
    n = pd.read_parquet(PROCESSED / "cfpb_narratives.parquet", columns=["complaint_id", "date_received",
                                                                         "narrative_words"])
    df = s.merge(n, on="complaint_id", how="inner")
    df = df[df["date_received"] < "2024-01-01"].copy()          # 2024 is a partial year (97 rows)
    df["quarter"] = df["date_received"].dt.to_period("Q").astype(str)
    df["confidence"] = df[["p_group_hardship", "p_group_contests", "p_group_none"]].max(axis=1)
    df["low_conf"] = df["confidence"] < LOW_CONF
    df["hardship"] = df["hardship_group"] == "hardship"
    df["log_words"] = np.log1p(df["narrative_words"])
    return df


def text_checks(ref: pd.DataFrame, cur: pd.DataFrame) -> dict:
    n = len(cur)
    out = {"n": n,
           "psi_group_mix": psi_cat(ref["hardship_group"], cur["hardship_group"]),
           "psi_type_mix": psi_cat(ref["hardship_type"], cur["hardship_type"]),
           "psi_text_length": psi(ref["log_words"], cur["log_words"]),
           "psi_confidence": psi(ref["confidence"], cur["confidence"])}
    for col in ("hardship", "low_conf"):
        p_ref, p_cur = ref[col].mean(), cur[col].mean()
        lo, hi = control_band(p_ref, n)
        out[f"{col}_share"] = p_cur
        out[f"{col}_band"] = [lo, hi]
        out[f"{col}_alert"] = bool(p_cur < lo or p_cur > hi)
    out["psi_alerts"] = {k: psi_status(v) for k, v in out.items() if k.startswith("psi_")}
    return out


def text_backtest() -> dict:
    df = text_frame()
    ref = df[df["date_received"].dt.year.isin([2018, 2019])]
    rows = {}
    for q, cur in df[df["date_received"] >= "2020-01-01"].groupby("quarter"):
        rows[q] = text_checks(ref, cur)
    first = next((q for q, r in rows.items() if r["hardship_alert"]), None)
    yearly = {str(y): text_checks(ref, c) for y, c in df[df["date_received"] >= "2020-01-01"]
              .groupby(df["date_received"].dt.year)}

    # audit sample: the 14B teacher labelled a random 4,000; agreement with the student per year is the
    # direct quality check a monthly human audit would provide in production
    t = pd.read_parquet(PROCESSED / "hardship_labels_qwen14b.parquet", columns=["id", "hardship_type"])
    t = t.rename(columns={"id": "complaint_id", "hardship_type": "teacher_type"})
    from wbd.models.distill import hardship_group  # type -> group mapping used everywhere
    a = df.merge(t, on="complaint_id")
    a["teacher_group"] = a["teacher_type"].map(hardship_group)
    audit = (a.assign(agree=a["teacher_group"] == a["hardship_group"])
             .groupby(a["date_received"].dt.year)["agree"].agg(["mean", "size"]).round(3))
    return {"reference": "2018-2019", "n_reference": len(ref),
            "reference_hardship_share": round(ref["hardship"].mean(), 4),
            "reference_low_conf_share": round(ref["low_conf"].mean(), 4),
            "quarters": {q: _round(r) for q, r in rows.items()},
            "years": {y: _round(r) for y, r in yearly.items()},
            "first_hardship_alert_quarter": first,
            "n_quarters_hardship_alert": sum(r["hardship_alert"] for r in rows.values()),
            "n_quarters": len(rows),
            "max_psi_group_mix": round(max(r["psi_group_mix"] for r in rows.values()), 4),
            "audit_agreement_by_year": {str(k): v for k, v in audit.to_dict("index").items()}}


def _round(d):
    if isinstance(d, dict):
        return {k: _round(v) for k, v in d.items()}
    if isinstance(d, list):
        return [_round(v) for v in d]
    if isinstance(d, (float, np.floating)):
        return round(float(d), 4)
    if isinstance(d, np.bool_):
        return bool(d)
    return d


# ---------------------------------------------------------------- risk-side backtest
def rollrate_backtest() -> dict:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score

    from wbd.models.rollrate import CAT, FEATURES, NUM, TEST_FROM, load, lr_model
    num, cat = FEATURES["+REASON"]
    df = load()
    df = df[(df["dpd_at_start"] > 0) & (df["reason_lc"] != "NATURAL_DISASTER")].reset_index(drop=True)
    df["hardship_type"] = df["hardship_type"].cat.remove_unused_categories()
    clean = df[df["cohort"] == "clean"]
    tr = clean[clean["start"] < TEST_FROM]
    sets = {"test": clean[clean["start"] >= TEST_FROM], "stress": df[df["cohort"] == "covid_overlap"]}
    cols = num + cat
    model = lr_model(num, cat).fit(tr[cols], tr["bad"])
    p_tr = model.predict_proba(tr[cols])[:, 1]
    res = {"model": "logistic regression, BASE + stated hardship reason (Step 5 headline model)",
           "n_train": len(tr)}
    auc_valid = None
    for k, d in sets.items():
        p = model.predict_proba(d[cols])[:, 1]
        y = d["bad"].to_numpy()
        auc = roc_auc_score(y, p)
        auc_valid = auc if k == "test" else auc_valid
        feat_psi = {c: psi(tr[c].fillna(tr[c].median()), d[c].fillna(tr[c].median())) for c in NUM}
        feat_psi.update({c: psi_cat(tr[c].astype(str), d[c].astype(str)) for c in CAT + ["hardship_type"]})
        top = dict(sorted(feat_psi.items(), key=lambda kv: -kv[1])[:5])
        r = {"n": len(d), "observed_bad": y.mean(), "mean_predicted": p.mean(), "gap": p.mean() - y.mean(),
             "ece": ece(y, p), "auc": auc, "score_psi": psi(p_tr, p), "score_psi_status": psi_status(psi(p_tr, p)),
             "top_feature_psi": top,
             "n_features_watch_or_act": sum(v >= PSI_WATCH for v in feat_psi.values())}
        r["recalibrate"] = bool(r["ece"] > ECE_MAX or abs(r["gap"]) > GAP_MAX)
        r["review"] = bool(auc_valid is not None and k != "test" and auc < auc_valid - AUC_DROP)
        res[k] = r

    # recalibration on STRESS: Platt map on the first 3 months (matured outcomes), judged on the rest
    st = sets["stress"].copy()
    st["p"] = model.predict_proba(st[cols])[:, 1]
    cut = st["start"].min() + pd.DateOffset(months=3)
    fit, held = st[st["start"] < cut], st[st["start"] >= cut]
    logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))  # noqa: E731
    platt = LogisticRegression().fit(logit(fit["p"]).to_numpy().reshape(-1, 1), fit["bad"])
    p_new = platt.predict_proba(logit(held["p"]).to_numpy().reshape(-1, 1))[:, 1]
    y = held["bad"].to_numpy()
    res["recalibration"] = {
        "fit_on": f"STRESS plans starting before {cut:%Y-%m-%d} (n={len(fit)})",
        "evaluated_on": f"STRESS plans from {cut:%Y-%m-%d} (n={len(held)})",
        "before": {"ece": ece(y, held["p"].to_numpy()), "gap": held["p"].mean() - y.mean(),
                   "auc": roc_auc_score(y, held["p"])},
        "after": {"ece": ece(y, p_new), "gap": p_new.mean() - y.mean(), "auc": roc_auc_score(y, p_new)},
        "curve_before": _curve(y, held["p"].to_numpy()), "curve_after": _curve(y, p_new)}
    res["recalibration"]["ece_ci_after_minus_before"] = _boot_ece_diff(y, held["p"].to_numpy(), p_new)
    # escalation rule: if calibration is still out of tolerance after a recalibration, the shift is more than
    # a level change -> model review (retrain / redevelop), not another recalibration
    after = res["recalibration"]["after"]
    res["recalibration"]["escalate_to_review"] = bool(after["ece"] > ECE_MAX or abs(after["gap"]) > GAP_MAX)
    return _round(res)


def _curve(y, p, bins: int = 10) -> list[list[float]]:
    q = pd.qcut(p, bins, labels=False, duplicates="drop")
    g = pd.DataFrame({"y": y, "p": p, "q": q}).groupby("q").mean()
    return g[["p", "y"]].round(4).to_numpy().tolist()


def _boot_ece_diff(y, p0, p1, n: int = 1000) -> list[float]:
    rng = np.random.default_rng(SEED)
    d = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        d.append(ece(y[i], p1[i]) - ece(y[i], p0[i]))
    return [float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))]


# ---------------------------------------------------------------- Evidently HTML reports
def evidently_reports() -> list[str]:
    from evidently import ColumnMapping
    from evidently.metric_preset import DataDriftPreset
    from evidently.report import Report

    from wbd.models.rollrate import CAT, NUM, TEST_FROM, load
    OUT.mkdir(parents=True, exist_ok=True)
    df = text_frame()
    cols = ["hardship_group", "hardship_type", "confidence", "log_words", "p_group_hardship"]
    ref = df[df["date_received"].dt.year.isin([2018, 2019])][cols]
    cur = df[df["date_received"].dt.year.isin([2022, 2023])][cols]
    cm = ColumnMapping(numerical_features=["confidence", "log_words", "p_group_hardship"],
                       categorical_features=["hardship_group", "hardship_type"])
    r = Report(metrics=[DataDriftPreset()])
    r.run(reference_data=ref, current_data=cur, column_mapping=cm)
    p1 = OUT / "evidently_text_drift_2018-19_vs_2022-23.html"
    r.save_html(str(p1))

    lc = load()
    lc = lc[(lc["dpd_at_start"] > 0) & (lc["reason_lc"] != "NATURAL_DISASTER")]
    tr = lc[(lc["cohort"] == "clean") & (lc["start"] < TEST_FROM)]
    st = lc[lc["cohort"] == "covid_overlap"]
    feats = NUM + CAT + ["hardship_type"]
    r2 = Report(metrics=[DataDriftPreset()])
    r2.run(reference_data=tr[feats].astype({c: str for c in CAT + ["hardship_type"]}),
           current_data=st[feats].astype({c: str for c in CAT + ["hardship_type"]}),
           column_mapping=ColumnMapping(numerical_features=NUM, categorical_features=CAT + ["hardship_type"]))
    p2 = OUT / "evidently_rollrate_drift_train_vs_stress.html"
    r2.save_html(str(p2))
    share = lambda rep: rep.as_dict()["metrics"][0]["result"]  # noqa: E731
    return [str(p1.relative_to(ROOT)), str(p2.relative_to(ROOT)),
            {"text_drifted_share": round(share(r)["share_of_drifted_columns"], 3),
             "rollrate_drifted_share": round(share(r2)["share_of_drifted_columns"], 3)}]


# ---------------------------------------------------------------- figures
def figures(res: dict) -> None:
    import matplotlib.pyplot as plt

    from wbd.analysis.rollrate_figures import BLUE, GRAY, ORANGE, style
    t = res["text"]
    qs = list(t["quarters"])
    share = [t["quarters"][q]["hardship_share"] * 100 for q in qs]
    lo = [t["quarters"][q]["hardship_band"][0] * 100 for q in qs]
    hi = [t["quarters"][q]["hardship_band"][1] * 100 for q in qs]
    alert = [t["quarters"][q]["hardship_alert"] for q in qs]
    fig, ax = plt.subplots(figsize=(10, 4.6))
    x = np.arange(len(qs))
    ax.fill_between(x, lo, hi, color=GRAY, alpha=0.18, lw=0, label="Expected range (reference 2018-19, 3 sigma)")
    ax.axhline(t["reference_hardship_share"] * 100, color=GRAY, lw=1, ls="--")
    ax.plot(x, share, color=BLUE, lw=2, zorder=3, label="Share of complaints read as hardship")
    ax.scatter(x[alert], np.array(share)[alert], s=60, color=ORANGE, zorder=4, label="Alert raised")
    ax.scatter(x[~np.array(alert)], np.array(share)[~np.array(alert)], s=30, color=BLUE, zorder=4)
    ax.set_xticks(x[::2], [q.replace("Q", " Q") for q in qs[::2]], rotation=0, fontsize=9)
    ax.set_ylabel("% of complaints")
    style(ax, f"Hardship-mix check fired in {t['n_quarters_hardship_alert']} of {t['n_quarters']} quarters "
              "(2020-2023)", "Reference 2018-2019; quarterly batches scored by the deployed student")
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG / "fig_monitor_text.png", dpi=200)
    plt.close(fig)

    rc = res["rollrate"]["recalibration"]
    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    b, a = np.array(rc["curve_before"]), np.array(rc["curve_after"])
    ax.plot([0.1, 0.9], [0.1, 0.9], color=GRAY, lw=1, ls="--", label="Perfect calibration")
    ax.plot(b[:, 0], b[:, 1], "o-", color=ORANGE, lw=2, ms=6,
            label=f"Before (ECE {rc['before']['ece']:.3f})")
    ax.plot(a[:, 0], a[:, 1], "o-", color=BLUE, lw=2, ms=6, label=f"After recalibration (ECE {rc['after']['ece']:.3f})")
    ax.set_xlabel("Predicted bad rate (decile mean)")
    ax.set_ylabel("Observed bad rate")
    style(ax, "Stress period: recalibrated on 3 months", "of matured loans, judged on the later months")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / "fig_monitor_calibration.png", dpi=200)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-evidently", action="store_true")
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    res = {"thresholds": {"psi_watch": PSI_WATCH, "psi_act": PSI_ACT, "ece_max": ECE_MAX, "gap_max": GAP_MAX,
                          "auc_drop_review": AUC_DROP, "rate_band": "3 sigma binomial"},
           "text": text_backtest(), "rollrate": rollrate_backtest()}
    if not a.no_evidently:
        *paths, shares = evidently_reports()
        res["evidently"] = {"reports": paths, **shares}
    (OUT / "monitoring_backtest.json").write_text(json.dumps(res, indent=2))
    figures(res)
    t, r = res["text"], res["rollrate"]
    print(f"TEXT  ref hardship share {t['reference_hardship_share']:.3f}; alert in {t['n_quarters_hardship_alert']}/"
          f"{t['n_quarters']} quarters, first {t['first_hardship_alert_quarter']}; max group-mix PSI "
          f"{t['max_psi_group_mix']:.3f}; audit agreement {t['audit_agreement_by_year']}")
    for k in ("test", "stress"):
        x = r[k]
        print(f"RISK  {k}: n {x['n']} bad {x['observed_bad']:.3f} pred {x['mean_predicted']:.3f} ECE {x['ece']:.3f} "
              f"AUC {x['auc']:.3f} scorePSI {x['score_psi']:.3f} recalibrate={x['recalibrate']} review={x['review']} "
              f"top {x['top_feature_psi']}")
    rc = r["recalibration"]
    print(f"RECAL {rc['fit_on']} -> {rc['evaluated_on']}: ECE {rc['before']['ece']:.3f} -> {rc['after']['ece']:.3f} "
          f"(diff CI {rc['ece_ci_after_minus_before']}), gap {rc['before']['gap']:.3f} -> {rc['after']['gap']:.3f}")
    if "evidently" in res:
        print("EVIDENTLY", res["evidently"])


if __name__ == "__main__":
    main()
