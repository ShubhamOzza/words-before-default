"""Slide figures for Step 5 (delinquent population, pre-registered TEST Jul-2018 - Mar-2019).

  fig_lift.png        AUC lift from the hardship reason, with 95% paired-bootstrap CIs
  fig_calibration.png predicted vs observed bad rate by risk decile, BASE vs +REASON (LR)
  fig_groups.png      observed bad rate vs mean predicted risk per reason group (fairness view)

Usage: python -m wbd.analysis.rollrate_figures
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from wbd.config import PROCESSED, ROOT  # noqa: E402

REPORTS = ROOT / "reports"
FIG = REPORTS / "figures"
BLUE, ORANGE, GRAY, INK, INK2 = "#257de0", "#f47230", "#9c9c9c", "#191919", "#666666"


def style(ax, title: str, subtitle: str = "") -> None:
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#cccccc")
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="both", color="#eeeeee", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_title(title, loc="left", fontsize=12, color=INK, pad=22 if subtitle else 8)
    if subtitle:
        ax.text(0, 1.02, subtitle, transform=ax.transAxes, fontsize=9, color=INK2)


def fig_lift() -> None:
    main = json.loads((REPORTS / "rollrate_results_delinquent.json").read_text())["lift"]
    fair = json.loads((REPORTS / "rollrate_fairness_delinquent.json").read_text())["lift_vs_base"]
    rows = [("TEST · logistic regression", main["LR +REASON | TEST"], BLUE),
            ("TEST · gradient boosting", main["GBM +REASON | TEST"], BLUE),
            ("TEST · LR, sensitive reasons withheld", fair["TEST LR +REASON_WITHHELD"], ORANGE),
            ("TEST · GBM, sensitive reasons withheld", fair["TEST GBM +REASON_WITHHELD"], ORANGE),
            ("STRESS 2019-20 · logistic regression", main["LR +REASON | STRESS"], GRAY),
            ("STRESS 2019-20 · GBM (base fell to AUC 0.53)", main["GBM +REASON | STRESS"], GRAY)]
    fig, ax = plt.subplots(figsize=(9.6, 3.8), dpi=200)
    for i, (lab, r, c) in enumerate(rows[::-1]):
        lo, hi = r["ci95"]
        ax.plot([lo * 100, hi * 100], [i, i], color=c, linewidth=2, solid_capstyle="round")
        ax.plot(r["delta_auc"] * 100, i, "o", color=c, markersize=8, markeredgecolor="white", markeredgewidth=2)
        ax.text(hi * 100 + 0.25, i, f"+{r['delta_auc'] * 100:.1f}", va="center", fontsize=9, color=INK)
    ax.axvline(0, color=INK2, linewidth=1)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows[::-1]], fontsize=9)
    ax.set_xlabel("AUC gain from adding the hardship reason (points, 95% CI)", fontsize=9, color=INK2)
    style(ax, "Knowing why a borrower is in hardship adds a small, real gain",
          "Delinquent hardship-plan loans (LendingClub). TEST n=3,342; 1,000 paired bootstraps")
    fig.tight_layout()
    fig.savefig(FIG / "fig_lift.png")
    plt.close(fig)


def fig_calibration() -> None:
    p = pd.read_parquet(PROCESSED / "rollrate_test_preds_delinquent.parquet")
    fig, ax = plt.subplots(figsize=(5.2, 4.6), dpi=200)
    ax.plot([0.3, 0.85], [0.3, 0.85], color=GRAY, linewidth=1, linestyle="--")
    ax.text(0.82, 0.79, "perfect calibration", fontsize=8, color=INK2, ha="right", rotation=38)
    for col, c, lab in (("LR BASE", GRAY, "account data only"), ("LR +REASON", BLUE, "+ hardship reason")):
        q = pd.qcut(p[col], 10, labels=False)
        g = p.groupby(q).agg(pred=(col, "mean"), obs=("bad", "mean"))
        ax.plot(g["pred"], g["obs"], "-o", color=c, linewidth=2, markersize=6, markeredgecolor="white",
                markeredgewidth=1.5, label=lab)
    ax.set_xlabel("Mean predicted 12-month charge-off rate (decile)", fontsize=9, color=INK2)
    ax.set_ylabel("Observed rate", fontsize=9, color=INK2)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    style(ax, "Calibration on TEST (Jul-2018 to Mar-2019)", "Logistic regression; deciles of predicted risk")
    fig.tight_layout()
    fig.savefig(FIG / "fig_calibration.png")
    plt.close(fig)


def fig_groups() -> None:
    g = pd.DataFrame(json.loads((REPORTS / "rollrate_fairness_delinquent.json").read_text())["groups"]["TEST LR"])
    g = g[~g["group"].isin(["ALL", "SENSITIVE (all three)"])].sort_values("bad_rate")
    names = {"EXCESSIVE_OBLIGATIONS": "Excessive obligations", "MEDICAL": "Medical", "FAMILY_DEATH": "Death in family*",
             "INCOME_CURTAILMENT": "Income cut", "REDUCED_HOURS": "Reduced hours", "DISABILITY": "Disability*",
             "DIVORCE": "Divorce*", "UNEMPLOYMENT": "Unemployment"}
    fig, ax = plt.subplots(figsize=(8, 3.8), dpi=200)
    y = np.arange(len(g))
    ax.scatter(g["bad_rate"] * 100, y, s=60, color=INK, zorder=3, label="observed")
    ax.scatter(g["pred_base"] * 100, y, s=50, color=GRAY, zorder=3, label="predicted, account data only",
               edgecolors="white", linewidths=1.5)
    ax.scatter(g["pred_reason"] * 100, y, s=50, color=BLUE, zorder=3, label="predicted, + hardship reason",
               edgecolors="white", linewidths=1.5)
    ax.set_yticks(y, [f"{names[n]}  (n={k})" for n, k in zip(g["group"], g["n"])], fontsize=9)
    ax.set_xlabel("12-month charge-off rate, %", fontsize=9, color=INK2)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    style(ax, "The gain comes from unemployment and excessive obligations",
          "TEST, LR. *Sensitive (small n, wrong way for 2 of 3): withholding them loses no AUC")
    fig.tight_layout()
    fig.savefig(FIG / "fig_groups.png")
    plt.close(fig)


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fig_lift()
    fig_calibration()
    fig_groups()
    print(f"saved figures to {FIG}")


if __name__ == "__main__":
    main()
