"""Keyword safety net for the two needs the student misses most (found in the pre-registered gold run):
  - CONTEST language (the borrower says the debt is not owed, already paid, not theirs, wrong amount)
    -> student-driven routing sent 1 in 3 reference contests to a hardship menu or reminder;
  - STOP-CONTACT requests -> student caught only 53% (requested_remedy is the weakest field).
Rules only ever ADD human attention (escalation -> a specialist reads the case before anything is sent),
so they cannot break the supportive-only rule.

Written from the schema definitions and developed ONLY on the 3,799 non-gold complaints, scored against
the 14B teacher's labels (python -m wbd.treatment.safety_rules). The gold set was not read; any gold
re-run with these rules is post-hoc and reported as such (the pre-registered result stays the headline).
"""
from __future__ import annotations

import re

_I = re.IGNORECASE
CONTEST_RE = re.compile(
    r"\b(do(es)? ?n[o']?t owe|not owed?|never owed|i owe nothing|paid (\w+ ){0,3}(off|in full)|"
    r"already paid|was paid|never (received|got|took|applied|signed)|not my (loan|debt|account)|"
    r"identity theft|stolen identity|fraudulent(ly)?|unauthori[sz]ed|without my (permission|consent|authori[sz]ation)|"
    r"(i )?disput\w*|wrong amount|incorrect (amount|balance)|overcharg\w*|double[- ]charg\w*|charged twice|"
    r"illegal|usur\w*|not licensed|unlicensed|predatory|discharged in bankruptcy|statute of limitations|"
    r"(validat|verif)\w* (of )?(the |this )?debt)\b", _I)
STOP_RE = re.compile(
    r"\b(stop (calling|contacting|texting|emailing|harass\w*|the calls|all (contact|communication))|"
    r"(do not|don'?t|never) (call|contact|text|email) me|cease (and desist|all|communication|contact)|cease|"
    r"leave me alone|remove my (number|phone|email)|no (more|further) (calls|contact|communication)|"
    r"(asked|told|requested) (them|they|him|her)? ?(to )?(stop|not to call|not to contact))\b", _I)


# the borrower says the lender/collector contacted someone else about the debt (Reg F third-party contact)
THIRD_PARTY_RE = re.compile(
    r"\b(call\w*|contact\w*|text\w*|email\w*|told|tell\w*|spoke|spoken|talk\w*|reach\w* out to|harass\w*)\b"
    r"[^.]{0,25}\bmy (mother|mom|father|dad|sister|brother|parents?|family|relatives?|wife|husband|son|daughter|"
    r"aunt|uncle|grandmother|grandfather|friends?|neighbou?rs?|employer|boss|manager|co-?workers?|references?)\b",
    _I)


def third_party_hit(text: str) -> bool:
    return bool(THIRD_PARTY_RE.search(text or ""))


def contest_hit(text: str) -> bool:
    return bool(CONTEST_RE.search(text or ""))


def stop_hit(text: str) -> bool:
    return bool(STOP_RE.search(text or ""))


def develop() -> dict:
    """Recall / flag rate on the NON-gold complaints vs the teacher (development data only)."""
    from wbd.models import distill as D
    df, _ = D.load()
    tr = df[~df["gold"]]
    contest = tr["hardship_group"].eq("contests").to_numpy()
    stop = tr["requested_remedy"].eq("stop_contact").to_numpy()
    c = tr["text"].map(contest_hit).to_numpy()
    s = tr["text"].map(stop_hit).to_numpy()

    def prf(pred, y):
        tp = int((pred & y).sum())
        return {"teacher_positives": int(y.sum()), "recall": round(tp / max(y.sum(), 1), 3),
                "precision": round(tp / max(pred.sum(), 1), 3), "flag_rate": round(float(pred.mean()), 3)}

    tp = tr["reg_f_concern"].apply(lambda xs: "third_party_contact" in list(xs if xs is not None else [])).to_numpy()
    third = tr["text"].map(third_party_hit).to_numpy()
    return {"n": len(tr), "contest_rule": prf(c, contest), "stop_rule": prf(s, stop),
            "third_party_rule": prf(third, tp)}


TARGET_RECALL = 0.90


def thresholds() -> dict:
    """Probability thresholds on the student's VALIDATION split (380 complaints held out from training,
    not gold): the highest threshold whose recall against the teacher is >= TARGET_RECALL."""
    import json

    import numpy as np
    import pandas as pd

    from wbd.config import MODELS
    from wbd.models import distill as D
    base = MODELS / "students" / "private" / "students"
    meta = json.loads((base / "roberta-base" / "meta.json").read_text())
    p = pd.read_parquet(base / "roberta-base_preds.parquet")
    p = p[p["split"] == "val"].merge(pd.read_parquet(D.LABELS_FILE)[["id", "hardship_type", "requested_remedy"]]
                                     .assign(id=lambda d: d["id"].astype(str)), on="id")
    types, rem = meta["fields"]["hardship_type"], meta["fields"]["requested_remedy"]
    contest_idx = [i for i, t in enumerate(types) if D.hardship_group(t) == "contests"]
    p_contest = np.array([np.asarray(v)[contest_idx].sum() for v in p["p_hardship_type"]])
    p_stop = np.array([np.asarray(v)[rem.index("stop_contact")] for v in p["p_requested_remedy"]])
    out = {"n_val": len(p), "target_recall": TARGET_RECALL}
    for name, score, y in (("contest", p_contest, p["hardship_type"].map(D.hardship_group).eq("contests").to_numpy()),
                           ("stop_contact", p_stop, p["requested_remedy"].eq("stop_contact").to_numpy())):
        best = 0.05
        for t in np.round(np.arange(0.95, 0.04, -0.01), 2):
            if ((score >= t) & y).sum() / max(y.sum(), 1) >= TARGET_RECALL:
                best = float(t)
                break
        flag = score >= best
        argmax_flag = score >= 0.5
        out[name] = {"threshold": best, "teacher_positives": int(y.sum()),
                     "val_recall": round(float((flag & y).sum() / y.sum()), 3),
                     "val_precision": round(float((flag & y).sum() / max(flag.sum(), 1)), 3),
                     "val_flag_rate": round(float(flag.mean()), 3),
                     "val_recall_at_0.5": round(float((argmax_flag & y).sum() / y.sum()), 3)}
    return out


if __name__ == "__main__":
    import json
    print(json.dumps({"keyword_rules_on_non_gold": develop(), "student_thresholds_on_val": thresholds()}, indent=2))
