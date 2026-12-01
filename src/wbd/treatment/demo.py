"""End-to-end demo on SYNTHETIC borrower messages (written for the demo; not real complaints).

text -> signals -> recommendation (route, treatment, limits, reasons) -> guardrail-checked draft.
Output: reports/treatment_demo.json (used by the Step 7 app and the deck).
Usage: python -m wbd.treatment.demo
"""
from __future__ import annotations

import json

from wbd.config import ROOT
from wbd.treatment import drafts as DR
from wbd.treatment.policy import Account, recommend
from wbd.treatment.examples import EXAMPLES as MESSAGES
from wbd.treatment.signals import Extractor


def main() -> None:
    acc = Account()
    sigs = Extractor().extract(list(MESSAGES.values()))
    out = []
    for (name, text), s in zip(MESSAGES.items(), sigs):
        rec = recommend(s, acc)
        d = DR.draft(rec, acc, hardship=s.hardship_group == "hardship")
        out.append({"case": name, "message": text, "signals": s.to_dict(), "recommendation": rec.to_dict(),
                    "draft": d.text, "draft_source": d.source, "draft_findings": [f.__dict__ for f in d.findings]})
        print(f"\n== {name}\n  signals: {s.hardship_type} ({s.hardship_group}), ability {s.ability_to_pay}, intent "
              f"{s.intent_to_pay}, remedy {s.requested_remedy}, reg_f {s.reg_f_concern}, vuln {s.vulnerability}, "
              f"conf {s.confidence.get('hardship_group')}")
        print(f"  -> {rec.treatment} | route {rec.route} | escalations {rec.escalations} | call cap {rec.call_cap_7d}"
              f" | paused {rec.collection_paused} | restrictions {rec.restrictions}")
        print(f"  draft: {d.text}")
    (ROOT / "reports" / "treatment_demo.json").write_text(json.dumps(out, indent=2, default=str))


if __name__ == "__main__":
    main()
