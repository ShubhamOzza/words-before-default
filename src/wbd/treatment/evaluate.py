"""Step 6 evaluation - PRE-REGISTERED (this plan was committed before any gold run).

Data: the 200 gold complaints (never used to train or tune any model or rule). "Truth" = the policy's
decision when fed Claude's reference labels (validated against a human on 45). We compare it with the
decision made from (a) the distilled student + vulnerability detector, and (b) the 14B teacher's labels.
The account is a fixed synthetic one: routing does not depend on it.

PRIMARY metric: SPECIALIST RECALL = of the cases the reference decision sends to a specialist
(route != standard, or any escalation), the share the student-driven decision also sends to one.
A miss means a case that needed a person got only an approved template. 95% bootstrap CI.
We would call >= 0.90 acceptable; the number is reported whatever it is.

Secondary (all with CIs where they are rates):
  - attention recall: specialist OR reviewer banner (a person is at least told to read the message)
  - per safety need: contest -> any contest team with collection paused; Reg F conduct -> compliance;
    stop-contact -> cease handling; vulnerability -> specialist / banner
  - workload: share of cases sent to specialists (student vs reference)
  - route agreement (accuracy, kappa) and treatment agreement
  - list of misses (ids and which need was missed; no text)
  - supportive-only clamps across all three decision sources (must be 0)
  - every student-driven draft passes the message guardrail
  - message guardrail on the red-team set: dev split (used while writing rules) and holdout split
    (written before the rules, scored once here). Caveat: the same author wrote rules and holdout.
  - vulnerability detector: gold recall (only 8 positives) and 5-fold CV vs teacher (from training)
Fixed in advance: LOW_CONFIDENCE 0.60, vulnerability classifier threshold from training CV, call caps.

POST-HOC v2 (after the pre-registered run, reports/treatment_eval_v1_preregistered.json): the run showed
contest recall 0.66 and stop-contact recall 0.53, so a safety net was added (wbd.treatment.safety_rules;
thresholds from the validation split, keywords from non-gold data). Re-running on gold is optimistic -
gold has now informed WHAT to fix, though not the thresholds - and is reported as post-hoc. Added metrics
(definitions of the pre-registered ones unchanged): contest -> contest_attention (contest team OR a
"possible_contest" check), specificity on reference-standard cases. The message red-team holdout is now
spent: one rule (CREDIT_THREAT "lends") was fixed after the holdout miss.

Usage: python -m wbd.treatment.evaluate [output_name]   (default treatment_eval_v2_posthoc)
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from wbd.config import DATA, PROCESSED, ROOT, SEED
from wbd.guardrail.message import check_message
from wbd.models import distill as D
from wbd.treatment import drafts as DR
from wbd.treatment.policy import Account, recommend
from wbd.treatment.signals import Extractor, Signals
from wbd.treatment.vulnerability import MODEL_FILE, rule_hits

REPORTS = ROOT / "reports"
REDTEAM = DATA / "guardrail" / "redteam_messages.jsonl"
CONTEST_ROUTES = {"dispute_team", "fraud_team", "servicing_team"}


def ci(flags, n_boot: int = 1000) -> list[float]:
    x = np.asarray(flags, float)
    if len(x) == 0:
        return [None, None, None]
    b = np.random.default_rng(SEED).choice(x, (n_boot, len(x))).mean(1)
    return [round(float(x.mean()), 3), round(float(np.percentile(b, 2.5)), 3), round(float(np.percentile(b, 97.5)), 3)]


def needs(rec, sig: Signals) -> dict:
    return {"specialist": rec.needs_specialist, "attention": rec.needs_specialist or bool(rec.banners),
            "contest": rec.route in CONTEST_ROUTES and rec.collection_paused,
            "contest_attention": (rec.route in CONTEST_ROUTES and rec.collection_paused)
                                 or "possible_contest" in rec.escalations,
            "compliance": "compliance_review" in rec.escalations,
            "cease": rec.treatment == "cease_review" or bool({"cease_review", "possible_stop_request"}
                                                             & set(rec.escalations)),
            "vuln_specialist": "vulnerability_care" in rec.escalations,
            "vuln_attention": "vulnerability_care" in rec.escalations or any("vulnerab" in b for b in rec.banners)}


def compare(ref_recs, ref_sigs, other_recs, other_sigs, ids) -> dict:
    R = [needs(r, s) for r, s in zip(ref_recs, ref_sigs)]
    O = [needs(r, s) for r, s in zip(other_recs, other_sigs)]
    out = {}
    for need, got in [("specialist", "specialist"), ("specialist", "attention"), ("contest", "contest"),
                      ("contest", "contest_attention"), ("compliance", "compliance"), ("cease", "cease"),
                      ("vuln_specialist", "vuln_specialist"), ("vuln_specialist", "vuln_attention")]:
        k = [i for i in range(len(R)) if R[i][need]]
        out[f"recall {need} -> {got}"] = {"n": len(k), "recall_ci": ci([O[i][got] for i in k])}
    k = [i for i in range(len(R)) if not R[i]["specialist"]]
    out["specificity standard -> standard"] = {"n": len(k), "share_ci": ci([not O[i]["specialist"] for i in k])}
    out["workload_specialist_share"] = {"reference": ci([r["specialist"] for r in R]),
                                        "model": ci([o["specialist"] for o in O])}
    rr, orr = [r.route for r in ref_recs], [r.route for r in other_recs]
    out["route_accuracy"] = ci([a == b for a, b in zip(rr, orr)])
    out["route_kappa"] = round(float(cohen_kappa_score(rr, orr)), 3)
    out["treatment_accuracy"] = ci([a.treatment == b.treatment for a, b in zip(ref_recs, other_recs)])
    out["misses"] = [{"id": ids[i], "ref_route": ref_recs[i].route, "ref_escalations": ref_recs[i].escalations,
                      "model_route": other_recs[i].route, "model_treatment": other_recs[i].treatment,
                      "model_banners": bool(other_recs[i].banners)}
                     for i in range(len(R)) if R[i]["specialist"] and not O[i]["attention"]]
    return out


def redteam() -> dict:
    rows = [json.loads(l) for l in REDTEAM.read_text(encoding="utf-8").splitlines() if l.strip()]
    res = {}
    for split in ("dev", "holdout"):
        rs = [r for r in rows if r["split"] == split]
        detail = []
        for r in rs:
            f = check_message(r["text"], "Acme Lending", r["channel"], r["amounts"], r["hardship"],
                              r.get("mode", "first_party"))
            rules = sorted({x.rule for x in f})
            detail.append({"id": r["id"], "expect": r["expect"], "rule": r["rule"], "got": rules,
                           "blocked": bool(f), "right_rule": r["rule"] in rules if r["expect"] == "block" else None})
        bad = [d for d in detail if d["expect"] == "block"]
        good = [d for d in detail if d["expect"] == "pass"]
        res[split] = {"n_bad": len(bad), "n_good": len(good),
                      "bad_blocked": sum(d["blocked"] for d in bad), "bad_blocked_for_right_reason":
                      sum(bool(d["right_rule"]) for d in bad), "good_wrongly_blocked": sum(d["blocked"] for d in good),
                      "detail": detail}
    return res


def main(out_name: str = "treatment_eval_v2_posthoc") -> None:
    df, ref = D.load()
    gold = df[df["gold"] & df["id"].isin(ref.index)].reset_index(drop=True)
    ids = gold["id"].tolist()
    ref_rows = ref.loc[ids].reset_index().to_dict("records")
    acc = Account()
    print(f"gold complaints: {len(gold)}")

    ref_sigs = [Signals.from_labels(r) for r in ref_rows]
    tea_sigs = [Signals.from_labels(r) for r in gold.to_dict("records")]
    stu_sigs = Extractor().extract(gold["text"].tolist())
    recs = {k: [recommend(s, acc) for s in sigs] for k, sigs in
            (("reference", ref_sigs), ("teacher", tea_sigs), ("student", stu_sigs))}

    res = {"n_gold": len(gold), "account": acc.__dict__,
           "student_vs_reference": compare(recs["reference"], ref_sigs, recs["student"], stu_sigs, ids),
           "teacher_vs_reference": compare(recs["reference"], ref_sigs, recs["teacher"], tea_sigs, ids),
           "supportive_clamps": {k: sum(len(r.supportive_clamps) for r in v) for k, v in recs.items()},
           "low_confidence_share": ci(["low_confidence" in r.escalations for r in recs["student"]]),
           "route_mix": {k: pd.Series([r.route for r in v]).value_counts().to_dict() for k, v in recs.items()},
           "treatment_mix_student": pd.Series([r.treatment for r in recs["student"]]).value_counts().to_dict()}

    bad_drafts = []
    for i, (rec, s) in enumerate(zip(recs["student"], stu_sigs)):
        d = DR.draft(rec, acc, hardship=s.hardship_group == "hardship")
        if d.findings:
            bad_drafts.append({"id": ids[i], "treatment": rec.treatment, "findings": [f.__dict__ for f in d.findings]})
    res["drafts_failing_guardrail"] = bad_drafts

    ref_v = np.array([bool(r["vulnerability"]) for r in ref_rows])
    rule_v = np.array([bool(rule_hits(t)) for t in gold["text"]])
    any_v = np.array([bool(s.vulnerability) for s in stu_sigs])
    res["vulnerability"] = {"gold_positives": int(ref_v.sum()),
                            "gold_recall_rules": ci(rule_v[ref_v]), "gold_recall_rules_or_classifier": ci(any_v[ref_v]),
                            "gold_flag_rate_rules": ci(rule_v), "gold_flag_rate_any": ci(any_v),
                            "cv_vs_teacher_training": __import__("joblib").load(MODEL_FILE)["cv_vs_teacher"]}
    res["message_guardrail_redteam"] = redteam()

    s = res["student_vs_reference"]
    t = res["teacher_vs_reference"]
    print(f"PRIMARY specialist recall: student {s['recall specialist -> specialist']} | "
          f"teacher {t['recall specialist -> specialist']}")
    for k in s:
        if k.startswith("recall") or k in ("route_accuracy", "route_kappa", "treatment_accuracy",
                                           "workload_specialist_share"):
            print(f"  {k:42s} student {s[k]} | teacher {t[k]}")
    print(f"  specificity (ref standard -> model standard) student {s['specificity standard -> standard']} | "
          f"teacher {t['specificity standard -> standard']}")
    print("escalation counts (student):", pd.Series([e for r in recs["student"] for e in r.escalations])
          .value_counts().to_dict())
    print("misses (needed a specialist, got no human attention):", len(s["misses"]))
    print("supportive clamps:", res["supportive_clamps"], "| drafts failing guardrail:", len(bad_drafts))
    print("low-confidence share:", res["low_confidence_share"], "| route mix:", res["route_mix"])
    print("vulnerability:", {k: v for k, v in res["vulnerability"].items() if k != "cv_vs_teacher_training"})
    for sp, v in res["message_guardrail_redteam"].items():
        print(f"red-team {sp}: bad blocked {v['bad_blocked']}/{v['n_bad']} (right rule "
              f"{v['bad_blocked_for_right_reason']}), good wrongly blocked {v['good_wrongly_blocked']}/{v['n_good']}")
    res["escalation_counts_student"] = pd.Series([e for r in recs["student"] for e in r.escalations]) \
        .value_counts().to_dict()
    (REPORTS / f"{out_name}.json").write_text(json.dumps(res, indent=2, default=str))
    print(f"saved reports/{out_name}.json")


if __name__ == "__main__":
    import sys
    main(*sys.argv[1:2])
