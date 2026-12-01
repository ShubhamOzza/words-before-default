"""Borrower text -> structured signals the treatment policy reads.

Pipeline: PII masking (wbd.data.pii) -> RoBERTa student (hardship type, ability, intent, remedy,
distress) + TF-IDF/bge Reg F classifiers (Step 4's validated choice) + vulnerability detector.
Every field carries the model's confidence so the policy can send unsure cases to a human.

Signals can also be built from labels (reference or teacher) with Signals.from_labels, which is how the
evaluation compares decisions made from model output with decisions made from reference labels.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import joblib
import numpy as np

from wbd.config import MODELS
from wbd.data.pii import mask
from wbd.models import distill as D
from wbd.treatment import safety_rules as SR

STUDENT_DIR = MODELS / "students" / "private" / "students" / "roberta-base"
TFIDF_BUNDLE = MODELS / "distilled" / "hardship_student.joblib"
REG_F_USED = D.REG_F_USED


@dataclass
class Signals:
    hardship_type: str = "none"
    hardship_group: str = "none"
    ability_to_pay: str = "unclear"
    intent_to_pay: str = "unclear"
    requested_remedy: str = "none"
    distress: str = "low"
    reg_f_concern: list[str] = field(default_factory=list)
    vulnerability: list[str] = field(default_factory=list)       # rule categories or "unspecified"
    vulnerability_rule_hit: bool = False                          # high-precision keyword evidence
    contest_keywords: bool = False                                # safety net (wbd.treatment.safety_rules)
    stop_keywords: bool = False
    confidence: dict = field(default_factory=dict)                # field -> max class probability,
                                                                  # plus p_contest and p_stop_contact

    @classmethod
    def from_labels(cls, rec: dict) -> "Signals":
        """Signals from human / reference / teacher labels (confidence 1, rule evidence = any label)."""
        vul = _as_list(rec.get("vulnerability"))
        return cls(hardship_type=rec["hardship_type"], hardship_group=D.hardship_group(rec["hardship_type"]),
                   ability_to_pay=rec["ability_to_pay"], intent_to_pay=rec["intent_to_pay"],
                   requested_remedy=rec["requested_remedy"], distress=rec.get("distress", "low"),
                   reg_f_concern=[x for x in _as_list(rec.get("reg_f_concern")) if x in REG_F_USED],
                   vulnerability=vul, vulnerability_rule_hit=bool(vul), confidence={})

    def to_dict(self) -> dict:
        return asdict(self)


class Extractor:
    """Loads the three models once; extract() takes raw borrower text."""

    def __init__(self, student_dir=STUDENT_DIR, tfidf_bundle=TFIDF_BUNDLE, vulnerability=None):
        from wbd.models import finetune as FT
        from wbd.treatment.vulnerability import VulnerabilityDetector
        self.FT = FT
        self.model, self.tok, self.meta = FT.load_student(student_dir)
        self.bundle = joblib.load(tfidf_bundle)
        self.vuln = vulnerability or VulnerabilityDetector()

    def extract(self, texts: list[str]) -> list[Signals]:
        masked = [mask(t) or "" for t in texts]
        probs, _ = self.FT.predict(self.model, self.tok, masked, self.meta["max_len"], batch=16)
        Xs = {"tfidf": self.bundle["vectorizer"].transform(masked)}
        if any(self.bundle["tasks"][f"rf_{l}"]["choice"]["kind"] != "tfidf" for l in REG_F_USED):
            Xs["emb"] = D.embed(masked)
        rf = {}
        for l in REG_F_USED:
            classes, P = D.proba(self.bundle["tasks"][f"rf_{l}"]["models"], Xs)
            rf[l] = classes[P.argmax(1)] == 1
        vul = self.vuln.detect(masked)
        types = np.array(self.meta["fields"]["hardship_type"])
        groups = np.array([D.hardship_group(t) for t in types])
        out = []
        for i in range(len(texts)):
            pick = {f: self.meta["fields"][f][int(probs[f][i].argmax())] for f in self.meta["fields"]}
            p_group = {g: float(probs["hardship_type"][i][groups == g].sum()) for g in ("hardship", "contests", "none")}
            group = max(p_group, key=p_group.get)
            htype = pick["hardship_type"]
            if D.hardship_group(htype) != group:          # keep type consistent with the more reliable group call
                mask_g = groups == group
                htype = str(types[mask_g][probs["hardship_type"][i][mask_g].argmax()])
            conf = {f: round(float(probs[f][i].max()), 3) for f in self.meta["fields"]}
            conf["hardship_group"] = round(p_group[group], 3)
            conf["p_contest"] = round(p_group["contests"], 3)
            conf["p_stop_contact"] = round(float(probs["requested_remedy"][i][
                self.meta["fields"]["requested_remedy"].index("stop_contact")]), 3)
            out.append(Signals(hardship_type=htype, hardship_group=group, ability_to_pay=pick["ability_to_pay"],
                               intent_to_pay=pick["intent_to_pay"], requested_remedy=pick["requested_remedy"],
                               distress=pick["distress"],
                               reg_f_concern=[l for l in REG_F_USED if rf[l][i] or (
                                   l == "third_party_contact" and SR.third_party_hit(masked[i]))],
                               vulnerability=vul[i]["categories"], vulnerability_rule_hit=bool(rule_cats(vul[i])),
                               contest_keywords=SR.contest_hit(masked[i]), stop_keywords=SR.stop_hit(masked[i]),
                               confidence=conf))
        return out


def _as_list(x) -> list[str]:
    """Labels come as lists (JSONL), numpy arrays (parquet) or None."""
    return [] if x is None else [str(v) for v in list(x)]


def rule_cats(v: dict) -> list[str]:
    return [c for c in v["categories"] if c != "unspecified"]
