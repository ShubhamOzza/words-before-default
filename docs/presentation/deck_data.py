"""Collect every number the deck shows from the result files, so the slides never carry hand-typed figures.

  python docs/presentation/deck_data.py   -> docs/presentation/deck_data.json (read by build_deck.js)
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "reports"


def load(name):
    return json.loads((R / name).read_text())


def main():
    rep = json.loads((R / "replication_embeddings_colab.json").read_text())
    rr = load("rollrate_results_delinquent.json")
    fair = load("rollrate_fairness_delinquent.json")
    v1 = load("treatment_eval_v1_preregistered.json")
    v2 = load("treatment_eval_v2_posthoc.json")
    mon = load("monitoring/monitoring_backtest.json")
    trends = pd.read_csv(R / "cfpb_trends_yearly.csv")
    hg = trends[trends["field"] == "hardship_group"].pivot(index="year", columns="value", values="share")
    t = mon["text"]
    dist = load("distill_results.json")
    stud = load("student_transformer_results.json")["roberta-base"]
    lift = load("replication_lift.json")["lifts"]
    minilm = load("replication_embeddings_minilm_local.json")
    fields = ["hardship_group", "hardship_type", "ability_to_pay", "intent_to_pay", "distress", "requested_remedy"]
    data = {
        "kappa": {f: {"teacher": dist[f]["teacher_vs_ref"]["kappa"], "roberta": stud[f]["kappa"]} for f in fields},
        "replication_lift": lift, "replication_minilm": minilm,
        "replication_raw": rep,
        "rollrate": {k: rr[k] for k in ("n_train", "n_test", "n_stress", "bad_test")} | {
            "lr_base": rr["test LR BASE"]["auc"], "lr_reason": rr["test LR +REASON"]["auc"],
            "gbm_base": rr["test GBM BASE"]["auc"], "gbm_reason": rr["test GBM +REASON"]["auc"],
            "lift": {k: v for k, v in rr["lift"].items() if k.endswith("| TEST") or k.endswith("| STRESS")}},
        "fairness": {"lift": fair["lift_vs_base"],
                     "groups": [g for g in fair["groups"]["TEST LR"]]},
        "treatment_v1_keys": list(v1.keys()), "treatment_v2_keys": list(v2.keys()),
        "cfpb_hardship_share": {str(y): round(float(v), 4) for y, v in hg["hardship"].items()},
        "cfpb_contest_share": {str(y): round(float(v), 4) for y, v in hg["contests"].items()},
        "monitor_quarters": [{"q": q, "share": r["hardship_share"], "lo": r["hardship_band"][0],
                              "hi": r["hardship_band"][1], "alert": r["hardship_alert"],
                              "psi": r["psi_group_mix"]} for q, r in t["quarters"].items()],
        "monitor_ref_share": t["reference_hardship_share"],
        "monitor_audit": t["audit_agreement_by_year"],
        "risk": {k: mon["rollrate"][k] for k in ("test", "stress")},
        "recal": mon["rollrate"]["recalibration"],
    }
    out = Path(__file__).with_name("deck_data.json")
    out.write_text(json.dumps(data, indent=1, default=str))
    print("wrote", out)


if __name__ == "__main__":
    main()
