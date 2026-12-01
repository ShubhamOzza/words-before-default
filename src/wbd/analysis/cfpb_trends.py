"""Recency check on the text side: how has borrower hardship language changed, 2015 - early 2024?

Why: the only public loans with hardship outcomes stop in 2020 (LendingClub), so we show separately
that the text signal is current, using CFPB complaints about installment / payday / personal-line /
earned-wage products and payday-debt collection (29,728 narratives; the newest public narratives -
the CFPB stopped publishing them later).

How:
  1. score   - label every narrative with the distilled RoBERTa student (Step 4; ~0.12 s each on CPU).
  2. analyse - yearly shares with 95% bootstrap CIs for hardship group / type, intent and ability;
               plus checks so a trend is not an artefact:
                 a) model-free: CFPB's own issue categories by year;
                 b) student vs 14B teacher yearly shares on the 4,000 complaints both labelled
                    (does the student's error change by year?);
                 c) which causes the student can detect at all.
               Industry-level only: no single company is analysed.
Caveats written into the output: complaints are not a random sample of borrowers (who complains,
and the CFPB's product/issue menus, changed over time); the student agrees with the reference at
kappa ~0.5, so levels are approximate - year-to-year differences are the quantity of interest.

Usage: python -m wbd.analysis.cfpb_trends score | analyse
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd

from wbd.config import MODELS, PROCESSED, ROOT, SEED
from wbd.models import distill as D
from wbd.models import finetune as FT

STUDENT = MODELS / "students" / "private" / "students" / "roberta-base"
SCORES = PROCESSED / "cfpb_student_scores.parquet"
REPORTS = ROOT / "reports"
FIELDS = ["hardship_type", "intent_to_pay", "ability_to_pay", "distress"]


def score() -> None:
    import torch
    torch.set_num_threads(max(1, torch.get_num_threads()))
    df = pd.read_parquet(PROCESSED / "cfpb_narratives.parquet")
    df = df[df["narrative_words"] >= 20].reset_index(drop=True)          # same floor as the labelling sample
    model, tok, meta = FT.load_student(STUDENT)
    t0, parts = time.time(), []
    step = 2000
    for i in range(0, len(df), step):
        chunk = df.iloc[i:i + step]
        probs, _ = FT.predict(model, tok, chunk["text"].tolist(), meta["max_len"], batch=16)
        out = pd.DataFrame({"complaint_id": chunk["complaint_id"].astype(str).values})
        for f in FIELDS:
            classes = np.array(meta["fields"][f])
            out[f] = classes[probs[f].argmax(1)]
            out[f"{f}_conf"] = probs[f].max(1)
        types = np.array(meta["fields"]["hardship_type"])
        groups = np.array([D.hardship_group(t) for t in types])
        for g in ("hardship", "contests", "none"):
            out[f"p_group_{g}"] = probs["hardship_type"][:, groups == g].sum(1)
        parts.append(out)
        done = i + len(chunk)
        print(f"{done:,}/{len(df):,} scored, {(time.time() - t0) / 60:.0f} min, "
              f"~{(time.time() - t0) / done * (len(df) - done) / 60:.0f} min left", flush=True)
    s = pd.concat(parts, ignore_index=True)
    s["hardship_group"] = s[["p_group_hardship", "p_group_contests", "p_group_none"]].to_numpy().argmax(1)
    s["hardship_group"] = np.array(["hardship", "contests", "none"])[s["hardship_group"]]
    s["student"], s["student_prompt_sha"] = meta["base_model"], meta.get("prompt_sha")
    s.to_parquet(SCORES, index=False)
    print(f"saved {SCORES}")


def share_ci(flags: pd.Series, n_boot: int = 1000, seed: int = SEED) -> tuple[float, float, float]:
    """Share of True with a 95% bootstrap CI."""
    x = flags.to_numpy().astype(float)
    rng = np.random.default_rng(seed)
    boots = rng.choice(x, (n_boot, len(x)), replace=True).mean(1)
    return float(x.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def yearly(df: pd.DataFrame, col: str, values: list[str]) -> pd.DataFrame:
    rows = []
    for y, g in df.groupby("year"):
        for v in values:
            m, lo, hi = share_ci(g[col] == v)
            rows.append({"year": int(y), "n": len(g), "field": col, "value": v,
                         "share": round(m, 4), "ci_lo": round(lo, 4), "ci_hi": round(hi, 4)})
    return pd.DataFrame(rows)


def analyse() -> None:
    nar = pd.read_parquet(PROCESSED / "cfpb_narratives.parquet")
    nar["complaint_id"] = nar["complaint_id"].astype(str)
    s = pd.read_parquet(SCORES).merge(nar[["complaint_id", "date_received", "product", "issue", "company"]],
                                      on="complaint_id")
    s["year"] = s["date_received"].dt.year
    last_day = s["date_received"].max()
    print(f"{len(s):,} narratives scored | {s['date_received'].min():%Y-%m-%d} to {last_day:%Y-%m-%d}")
    print("per year:", s["year"].value_counts().sort_index().to_dict())
    full = s[s["year"] < last_day.year] if last_day.month < 12 else s          # drop a partial final year
    res = {"n": len(s), "date_min": str(s["date_received"].min().date()), "date_max": str(last_day.date()),
           "n_per_year": s["year"].value_counts().sort_index().to_dict(),
           "partial_final_year_dropped": int(last_day.year) if last_day.month < 12 else None}

    # 1) student: hardship group / type, intent, ability by year
    tabs = [yearly(full, "hardship_group", ["hardship", "contests", "none"]),
            yearly(full, "hardship_type", ["job_loss", "reduced_income", "medical", "unexpected_expense",
                                           "family_event", "income_timing", "unspecified_hardship",
                                           "dispute", "fraud_claim", "servicing_error"]),
            yearly(full, "intent_to_pay", ["wants_to_pay", "refuses"]),
            yearly(full, "ability_to_pay", ["cannot_pay", "partial"])]
    trend = pd.concat(tabs, ignore_index=True)
    trend.to_csv(REPORTS / "cfpb_trends_yearly.csv", index=False)

    # among complaints that describe a real hardship: which causes, early vs recent
    h = full[full["hardship_group"] == "hardship"]
    early, recent = h[h["year"].between(2015, 2019)], h[h["year"] >= 2021]
    causes = ["job_loss", "reduced_income", "medical", "unexpected_expense", "family_event", "income_timing",
              "unspecified_hardship", "other"]
    mix = []
    for c in causes:
        a, b = share_ci(early["hardship_type"] == c), share_ci(recent["hardship_type"] == c)
        mix.append({"cause": c, "2015-2019": round(a[0], 3), "2015-2019 ci": [round(a[1], 3), round(a[2], 3)],
                    "2021-2023": round(b[0], 3), "2021-2023 ci": [round(b[1], 3), round(b[2], 3)],
                    "change_pts": round((b[0] - a[0]) * 100, 1)})
    res["hardship_cause_mix"] = {"n_2015_2019": len(early), "n_2021_on": len(recent), "rows": mix}
    print(pd.DataFrame(mix)[["cause", "2015-2019", "2021-2023", "change_pts"]].to_string(index=False))

    # check a) model-free: CFPB issue categories by year (top hardship-related issues)
    iss = full.assign(struggling=full["issue"].str.contains("Struggling to (?:pay|repay)|unable to pay", case=False,
                                                            regex=True),
                      fees=full["issue"].str.contains("fees or interest", case=False),
                      not_owed=full["issue"].str.contains("not owed", case=False))
    res["model_free_issue_share"] = iss.groupby("year")[["struggling", "fees", "not_owed"]].mean().round(3).to_dict()

    # check b) student vs teacher yearly shares on the 4,000 labelled complaints
    lab = pd.read_parquet(D.LABELS_FILE)[["id", "hardship_type"]].rename(columns={"id": "complaint_id"})
    lab["teacher_group"] = lab["hardship_type"].map(D.hardship_group)
    both = s.merge(lab[["complaint_id", "teacher_group"]], on="complaint_id")
    cmp_ = both.groupby("year").apply(lambda g: pd.Series({
        "n": len(g), "student_hardship": (g["hardship_group"] == "hardship").mean(),
        "teacher_hardship": (g["teacher_group"] == "hardship").mean(),
        "agreement": (g["hardship_group"] == g["teacher_group"]).mean()}), include_groups=False).round(3)
    res["student_vs_teacher_by_year"] = cmp_.reset_index().to_dict("records")
    print(cmp_.to_string())

    # check b2) which causes can the student see at all? (same 4,000 complaints)
    tb = s.merge(lab[["complaint_id", "hardship_type"]].rename(columns={"hardship_type": "teacher_type"}),
                 on="complaint_id")
    cov = pd.DataFrame({"teacher_share": tb["teacher_type"].value_counts(normalize=True),
                        "student_share": tb["hardship_type"].value_counts(normalize=True)}).fillna(0).round(4)
    res["type_coverage_on_labelled"] = cov.to_dict("index")
    blind = cov[(cov["teacher_share"] >= 0.005) & (cov["student_share"] < 0.2 * cov["teacher_share"])].index.tolist()
    res["causes_student_cannot_detect"] = blind
    print("causes the student (almost) never predicts:", blind)

    res["caveats"] = ["Complaints are a self-selected sample of borrowers, not the borrower population.",
                      "CFPB product/issue menus changed over time (e.g. 2017 redesign).",
                      "Student labels agree with the reference at kappa ~0.5: read changes, not levels.",
                      "The student almost never predicts rare causes (see causes_student_cannot_detect); "
                      "the cause mix is only meaningful for job_loss, medical, reduced_income, unspecified.",
                      "Narratives end Feb-2024: as of Nov-2026 the CFPB API and bulk file carry no narrative "
                      "column, so we use a public mirror (BEE-spoke-data/consumer-finance-complaints)."]
    (REPORTS / "cfpb_trends.json").write_text(json.dumps(res, indent=2, default=str))
    print("saved reports/cfpb_trends.json and reports/cfpb_trends_yearly.csv")


def figure() -> None:
    """reports/figures/fig_cfpb_trend.png: hardship vs contest share by year, plus CFPB's own issue tag."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from wbd.analysis.rollrate_figures import BLUE, GRAY, INK, INK2, ORANGE, style

    t = pd.read_csv(REPORTS / "cfpb_trends_yearly.csv")
    iss = pd.DataFrame(json.loads((REPORTS / "cfpb_trends.json").read_text())["model_free_issue_share"])
    iss.index = iss.index.astype(int)
    fig, ax = plt.subplots(figsize=(8.4, 4.2), dpi=200)
    ax.axvspan(2019.5, 2020.5, color="#f3f3f3", zorder=0)
    ax.text(2020, 3, "COVID\n2020", ha="center", fontsize=8, color=INK2)
    for v, c, lab in (("contests", ORANGE, "Contests: dispute, fraud claim, servicing error"),
                      ("hardship", BLUE, "Describes a financial hardship")):
        s = t[(t["field"] == "hardship_group") & (t["value"] == v)]
        ax.fill_between(s["year"], s["ci_lo"] * 100, s["ci_hi"] * 100, color=c, alpha=0.15, linewidth=0)
        ax.plot(s["year"], s["share"] * 100, "-o", color=c, linewidth=2, markersize=5, markeredgecolor="white")
        ax.text(2023.15, s["share"].iloc[-1] * 100, lab, va="center", fontsize=8.5, color=INK)
    ax.plot(iss.index, iss["struggling"] * 100, "--o", color=GRAY, linewidth=1.5, markersize=4)
    ax.text(2023.15, iss["struggling"].iloc[-1] * 100, "CFPB issue tag 'struggling to pay'\n(no model involved)",
            va="center", fontsize=8.5, color=INK2)
    ax.set_xlim(2014.7, 2026.6)
    ax.set_xticks(range(2015, 2024))
    ax.set_ylim(0, 65)
    ax.set_ylabel("% of complaints that year", fontsize=9, color=INK2)
    style(ax, "Recent complaints contest more and describe hardship less",
          "CFPB narratives on installment / payday / personal-line loans, 2015-2023 (n=28,728); "
          "95% bootstrap bands")
    fig.tight_layout()
    fig.savefig(REPORTS / "figures" / "fig_cfpb_trend.png")
    plt.close(fig)
    print("saved reports/figures/fig_cfpb_trend.png")


if __name__ == "__main__":
    {"score": score, "analyse": analyse, "figure": figure}[sys.argv[1]]()
