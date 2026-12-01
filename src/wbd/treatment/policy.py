"""Next-best-treatment policy: signals + account -> treatment, route, contact limits, reasons.

Why rules, not a learned model: choosing a treatment by its effect needs data on which treatment each
borrower got and what happened next (an uplift / A-B history). No public dataset has that, so a
"learned" recommender would only imitate labels. This is a transparent policy table that a CRO and
compliance can read line by line; a lender can later replace the treatment choice (never the
guardrails) with one learned from its own treatment history.

SUPPORTIVE-ONLY RULE (hard invariant, enforced in code and tested on every combination of signals):
text signals may only make treatment MORE supportive than the no-text baseline for the same account:
  call cap <= baseline cap, collection pause >= baseline, restrictions only added, never a harsher
  treatment. Text NEVER raises contact pressure, and the hardship reason never enters a risk score.
  (Reg B 1002.2(m): "credit transaction" includes collection procedures, so ECOA applies here.)

Human in the loop: every outbound message is approved by a person (wbd.treatment.review). On top of
that, cases with a route other than "standard" or any escalation are HANDLED by a specialist team,
not just approved. Fixed before evaluation:
  - LOW_CONFIDENCE: student's hardship-group probability < 0.60 -> a human checks the signals.
  - requested_remedy is the weakest field (gold kappa 0.36): it only ever leads to a human review
    (settlement / fee review / cease review) or to an option that is supportive anyway.
  - vulnerability: keyword-rule hit -> specialist; classifier-only -> banner for the approving reviewer.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

from wbd.treatment.signals import Signals

BASELINE_CALL_CAP_7D = 3          # delinquent account, no text: policy cap, well under Reg F's 7-in-7
HARDSHIP_CALL_CAP_7D = 2
CARE_CALL_CAP_7D = 1
LOW_CONFIDENCE = 0.60
# v2 safety net (added AFTER the pre-registered gold run showed contest recall 0.66 and stop-contact
# recall 0.53). Thresholds chosen on the student's validation split for 90% recall vs the teacher
# (reports/safety_rules_dev.json); keyword rules developed on non-gold complaints only.
CONTEST_FLAG = 0.18
STOP_FLAG = 0.13

ROUTES = ["standard", "hardship_specialist", "cease_review", "servicing_team", "dispute_team", "fraud_team"]
TREATMENTS = {
    "payment_reminder": "Friendly reminder with payment options",
    "payment_link": "Self-serve payment link; borrower says they want to pay",
    "options_menu": "Offer the hardship menu (lower payment plan, due-date change, short pause); ask how long",
    "due_date_change": "Move the due date to match pay dates",
    "payment_plan": "Lower-payment plan (agent sets the terms)",
    "hardship_pause": "Pause payments 30 days, then review with a specialist",
    "fee_review": "Review fees / interest for relief (human decision)",
    "settlement_review": "Review a settlement request (human decision)",
    "refusal_review": "Borrower declines to pay: human reads why; no added pressure",
    "fix_error": "Fix the account error; pause collection on the account until fixed",
    "dispute_review": "Pause collection; review the dispute and send verification",
    "fraud_investigation": "Pause collection; open an identity-theft investigation",
    "cease_review": "Borrower asked us to stop contact: human confirms; written notices only",
}


@dataclass
class Account:
    amount_due: float = 250.0
    due_date: str = "Dec 5"
    days_past_due: int = 15
    lender: str = "Acme Lending"
    channel: str = "email"


@dataclass
class Recommendation:
    treatment: str
    route: str = "standard"
    alternatives: list[str] = field(default_factory=list)
    escalations: list[str] = field(default_factory=list)
    banners: list[str] = field(default_factory=list)
    restrictions: list[str] = field(default_factory=list)
    call_cap_7d: int = BASELINE_CALL_CAP_7D
    collection_paused: bool = False
    pause_days: int = 0
    reasons: list[str] = field(default_factory=list)
    supportive_clamps: list[str] = field(default_factory=list)   # must stay empty; audited

    @property
    def needs_specialist(self) -> bool:
        return self.route != "standard" or bool(self.escalations)

    def to_dict(self) -> dict:
        return {**asdict(self), "needs_specialist": self.needs_specialist}


def baseline(account: Account) -> Recommendation:
    """What happens with no text at all (the comparison point for the supportive-only rule)."""
    return Recommendation("payment_reminder", reasons=[f"{account.days_past_due} days past due; no borrower message"])


def _route(rec: Recommendation, route: str) -> None:
    if ROUTES.index(route) > ROUTES.index(rec.route):
        rec.route = route


def _cap(rec: Recommendation, cap: int) -> None:
    rec.call_cap_7d = min(rec.call_cap_7d, cap)


def _add(lst: list, *items: str) -> None:
    for i in items:
        if i not in lst:
            lst.append(i)


def recommend(s: Signals, account: Account | None = None) -> Recommendation:
    account = account or Account()
    rec = baseline(account)
    rec.reasons = []
    g, t = s.hardship_group, s.hardship_type

    # 1) contests: stop collecting until the claim is resolved
    if t == "fraud_claim":
        rec.treatment, rec.collection_paused = "fraud_investigation", True
        _route(rec, "fraud_team")
        rec.reasons.append("Borrower says they did not take this loan: identity-theft review before any collection")
    elif t == "dispute":
        rec.treatment, rec.collection_paused = "dispute_review", True
        _route(rec, "dispute_team")
        rec.reasons.append("Borrower disputes the debt, amount or fees: pause and verify")
    elif t == "servicing_error":
        rec.treatment, rec.collection_paused = "fix_error", True
        _route(rec, "servicing_team")
        rec.reasons.append("Borrower reports an account error: fix it before collecting")
    # 2) hardship: match the option to what they say they can do
    elif g == "hardship":
        _cap(rec, HARDSHIP_CALL_CAP_7D)
        r, a = s.requested_remedy, s.ability_to_pay
        if r == "settlement":
            rec.treatment = "settlement_review"
            _add(rec.escalations, "remedy_review")
        elif r == "fee_or_interest_relief":
            rec.treatment = "fee_review"
            _add(rec.escalations, "remedy_review")
        elif t == "income_timing" or r == "due_date_change":
            rec.treatment = "due_date_change"
        elif a == "cannot_pay":
            rec.treatment, rec.pause_days = "hardship_pause", 30
            _route(rec, "hardship_specialist")
        elif a == "partial" or r == "payment_plan":
            rec.treatment = "payment_plan"
        elif a == "full":
            rec.treatment = "payment_link"
        else:
            rec.treatment = "options_menu"
        rec.alternatives = [x for x in ("payment_plan", "due_date_change", "hardship_pause") if x != rec.treatment]
        rec.reasons.append(f"Hardship described ({t.replace('_', ' ')}); ability to pay: {a}")
    # 3) no hardship, no contest
    else:
        if s.requested_remedy in ("settlement", "fee_or_interest_relief"):
            rec.treatment = "settlement_review" if s.requested_remedy == "settlement" else "fee_review"
            _add(rec.escalations, "remedy_review")
        elif s.intent_to_pay == "refuses":
            rec.treatment = "refusal_review"
            _add(rec.escalations, "refusal_review")
        elif s.intent_to_pay == "wants_to_pay":
            rec.treatment = "payment_link"
        rec.reasons.append("No hardship or dispute described")

    # 4) overlays - each only adds protection
    if s.requested_remedy == "stop_contact":
        _add(rec.restrictions, "written_channel_only")
        _cap(rec, 0)
        if rec.route in ("standard", "hardship_specialist"):
            rec.treatment = "cease_review"
            _route(rec, "cease_review")
        else:
            _add(rec.escalations, "cease_review")
        rec.reasons.append("Asked us to stop contacting them: a person confirms before any further contact")
    if s.reg_f_concern:
        _add(rec.escalations, "compliance_review")
        rec.reasons.append("Reports collector conduct (" + ", ".join(s.reg_f_concern).replace("_", " ") +
                           "): compliance reviews the account history")
        if {"excessive_calls", "threats_or_harassment"} & set(s.reg_f_concern):
            _cap(rec, CARE_CALL_CAP_7D)
        if "third_party_contact" in s.reg_f_concern:
            _add(rec.restrictions, "no_third_party_contact")
        if "contact_at_work_or_inconvenient_time" in s.reg_f_concern:
            _add(rec.restrictions, "no_workplace_contact")
        if "debt_not_validated" in s.reg_f_concern:
            rec.collection_paused = True
            _add(rec.escalations, "send_validation_information")
    if s.vulnerability_rule_hit:
        _add(rec.escalations, "vulnerability_care")
        _cap(rec, CARE_CALL_CAP_7D)
        if rec.route == "standard":
            _route(rec, "hardship_specialist")
        v = set(s.vulnerability)
        if "bereavement" in v:
            rec.pause_days = max(rec.pause_days, 30)
        if "military" in v:
            _add(rec.escalations, "scra_check")
        if "language_barrier" in v:
            _add(rec.escalations, "language_support")
        if "domestic_abuse" in v:
            _add(rec.restrictions, "safe_channel_only", "no_third_party_contact")
        rec.reasons.append("Vulnerability indicators: " + ", ".join(sorted(v)).replace("_", " "))
    elif s.vulnerability:
        _add(rec.banners, "Possible vulnerability (model flag): read the borrower's message before approving")
    if s.distress == "high":
        _add(rec.banners, "High distress expressed: use the care script")
        _cap(rec, HARDSHIP_CALL_CAP_7D)
    # 5) v2 safety net: model unsure or keywords suggest a contest / stop request -> a person checks first
    contested = rec.route in ("dispute_team", "fraud_team", "servicing_team")
    if not contested and (s.confidence.get("p_contest", 0) >= CONTEST_FLAG or s.contest_keywords):
        _add(rec.escalations, "possible_contest")
        rec.reasons.append("May be disputing the debt: a person checks before any collection message")
    already_cease = rec.treatment == "cease_review" or "cease_review" in rec.escalations
    if not already_cease and (s.confidence.get("p_stop_contact", 0) >= STOP_FLAG or s.stop_keywords):
        _add(rec.escalations, "possible_stop_request")
        _add(rec.restrictions, "written_channel_only")
        _cap(rec, 0)
        rec.reasons.append("May have asked us to stop contact: no calls until a person confirms")
    gc = s.confidence.get("hardship_group")
    if gc is not None and gc < LOW_CONFIDENCE:
        _add(rec.escalations, "low_confidence")
        rec.reasons.append(f"Model unsure about the situation ({gc:.0%}): a person checks the reading")
    return enforce_supportive_only(rec, baseline(account))


def enforce_supportive_only(rec: Recommendation, base: Recommendation) -> Recommendation:
    """Clamp anything harsher than the no-text baseline and record it (the list must stay empty)."""
    if rec.call_cap_7d > base.call_cap_7d:
        rec.supportive_clamps.append(f"call_cap {rec.call_cap_7d} > baseline {base.call_cap_7d}")
        rec.call_cap_7d = base.call_cap_7d
    if base.collection_paused and not rec.collection_paused:
        rec.supportive_clamps.append("pause removed")
        rec.collection_paused = True
    if rec.pause_days < base.pause_days:
        rec.supportive_clamps.append("pause shortened")
        rec.pause_days = base.pause_days
    if missing := set(base.restrictions) - set(rec.restrictions):
        rec.supportive_clamps.append(f"restrictions dropped {sorted(missing)}")
        rec.restrictions += sorted(missing)
    if rec.treatment not in TREATMENTS:
        rec.supportive_clamps.append(f"unknown treatment {rec.treatment}")
        rec.treatment = "options_menu"
    return rec
