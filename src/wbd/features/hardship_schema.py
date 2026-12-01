"""Hardship label schema + LLM prompt. Single source of truth for labelling,
validation, the distilled classifier and the app.

Labels are designed around collections decisions, not sentiment:
  - WHY the borrower missed (hardship_type) -> which treatment fits
  - HOW LONG it lasts (duration)          -> due-date change vs. longer plan
  - CAN they pay / WILL they pay          -> cure probability, can't-pay vs won't-pay
  - WHAT they ask for (requested_remedy)   -> offer the matching option
  - WHO needs care (vulnerability)         -> human handling, extra review
  - Collector conduct (reg_f_concern)      -> compliance escalation
"""
from __future__ import annotations

import hashlib
import json

HARDSHIP_TYPES = [
    "job_loss",            # lost job / laid off / business closed
    "reduced_income",      # hours or pay cut, benefits reduced, still employed
    "medical",             # illness, injury, hospital bills (self or family)
    "income_timing",       # payday doesn't line up with due date, paycheck delayed
    "unexpected_expense",  # car repair, home repair, emergency cost
    "family_event",        # divorce, death in family, new dependant, caregiving
    "dispute",             # disputes amount, fees, interest, or that the debt is owed
    "fraud_claim",         # identity theft / says they never took the loan
    "servicing_error",     # identifiable mistake on the account: payment not applied, wrong withdrawal
    "unspecified_hardship",  # says they cannot pay / are struggling, but names no outside cause
    "other",               # a specific outside cause not listed (school, stolen card, disaster...)
    "none",                # no hardship stated
]
DURATION = ["temporary", "permanent", "unclear", "not_applicable"]
# v1 used "none" here; a 7B model read it as "not stated" (52% of labels), so v2 says cannot_pay
ABILITY = ["full", "partial", "cannot_pay", "unclear"]
INTENT = ["wants_to_pay", "refuses", "unclear"]
REMEDY = ["payment_plan", "due_date_change", "fee_or_interest_relief", "settlement",
          "stop_contact", "refund", "fix_error", "information", "none"]
VULNERABILITY = ["elderly", "disability", "serious_illness", "military", "language_barrier",
                 "bereavement", "domestic_abuse", "severe_distress"]
REG_F = ["excessive_calls", "threats_or_harassment", "third_party_contact", "false_or_misleading",
         "contact_at_work_or_inconvenient_time", "debt_not_validated"]

FIELDS = {
    "hardship_type": HARDSHIP_TYPES,
    "duration": DURATION,
    "ability_to_pay": ABILITY,
    "intent_to_pay": INTENT,
    "requested_remedy": REMEDY,
}
LIST_FIELDS = {"vulnerability": VULNERABILITY, "reg_f_concern": REG_F}
NO_DURATION_TYPES = {"none", "dispute", "fraud_claim", "servicing_error"}

# v1 (first full run, Qwen2.5-7B) over-tagged reg_f (consumer's own calls counted as collector contact),
# read ability "none" as "not stated", and tagged elderly relatives as borrower vulnerability.
# v2 defines every value, says what does NOT count, and adds worked examples. Four rules were settled
# after a human-vs-Claude disagreement review on 41 gold complaints (2026-11-30): servicing_error is
# narrow; new unspecified_hardship; denying the debt = intent "refuses"; false_or_misleading is
# collection conduct only. Those rules made it v3 (a v2 run without them exists, so the name had to change).
PROMPT_VERSION = "v3"

_EXAMPLES = """EXAMPLE
### id: ex1
Lost my job in March. I told the collector I can pay $50 a month until I find work, but they call me every
day and called my mother saying I would be arrested.
-> {"id": "ex1", "hardship_type": "job_loss", "duration": "temporary", "ability_to_pay": "partial",
"intent_to_pay": "wants_to_pay", "requested_remedy": "payment_plan", "vulnerability": [],
"reg_f_concern": ["excessive_calls", "third_party_contact", "threats_or_harassment"], "distress": "high",
"evidence": "Lost my job in March."}
### id: ex2
I paid my loan off in June but they still report it as late. I called them three times and waited on hold
for hours. Please correct my credit report.
-> {"id": "ex2", "hardship_type": "servicing_error", "duration": "not_applicable", "ability_to_pay": "unclear",
"intent_to_pay": "unclear", "requested_remedy": "fix_error", "vulnerability": [], "reg_f_concern": [],
"distress": "low", "evidence": "they still report it as late"}
(ex2 has no reg_f_concern: the CONSUMER made the calls.)
### id: ex3
I never applied for this loan. Someone used my information. Stop emailing me.
-> {"id": "ex3", "hardship_type": "fraud_claim", "duration": "not_applicable", "ability_to_pay": "unclear",
"intent_to_pay": "refuses", "requested_remedy": "stop_contact", "vulnerability": [], "reg_f_concern": [],
"distress": "low", "evidence": "I never applied for this loan."}"""

PROMPT = f"""You label consumer complaints about installment loans, payday loans and debt collection
for a lender's collections team. Return one JSON object per complaint. Use only what the text says;
when something is not stated, use "unclear", [] or "none" as allowed. Never guess.

- "id": copy the id exactly.
- "hardship_type": the MAIN reason the consumer cannot or did not pay. One of {HARDSHIP_TYPES}.
    job_loss = lost job, laid off, business closed. reduced_income = still working but hours, pay or benefits cut.
    medical = illness, injury, hospital (self or family). income_timing = pay arrives late or after the due date.
    unexpected_expense = car or home repair, other emergency cost. family_event = divorce, death, new child, caregiving.
    dispute = contests fees, interest, the amount, the loan's legality, or that they owe it.
    fraud_claim = identity theft or never took this loan. servicing_error = an identifiable mistake on the
    account by the lender or collector (payment not applied, wrong withdrawal, autopay error, wrong credit
    reporting). Poor service alone (slow refund, cannot reach them, missing documents) is NOT servicing_error.
    unspecified_hardship = says they cannot pay, fell behind or are struggling, but names no outside cause
    (including "the payments are too high" or bankruptcy with no cause given).
    other = a specific outside cause not listed (school, stolen card, disaster). none = no difficulty paying
    and no dispute, fraud or account error.
- "duration": "temporary" or "permanent" only if the text says so; "unclear" if a hardship is described but not
    how long; "not_applicable" when hardship_type is none, dispute, fraud_claim or servicing_error.
- "ability_to_pay": what the consumer SAYS about paying now. "full" = can pay what is due; "partial" = can pay
    some or a smaller amount; "cannot_pay" = says they cannot pay anything now; "unclear" = not stated (most complaints).
- "intent_to_pay": "wants_to_pay" = says they want to pay or are paying; "refuses" = says they will not pay,
    OR says the whole debt is not theirs or not owed (fraud, already paid, discharged, wrong person);
    "unclear" = not stated.
- "requested_remedy": what they ask for. One of {REMEDY}. "none" if nothing specific.
- "vulnerability": list. Only what the consumer states about THEMSELVES or someone they care for at home.
    Allowed: {VULNERABILITY}. elderly = says they are a senior, retired or over 65. A relative who was contacted
    is NOT a vulnerability. Do not guess from writing style.
- "reg_f_concern": list of things the LENDER OR COLLECTOR did to the consumer. The consumer calling, emailing or
    waiting on hold is NOT a concern. Allowed:
    excessive_calls = repeated or daily calls/messages; threats_or_harassment = threatened jail, arrest, lawsuit or
    garnishment, or abusive/insulting language; third_party_contact = told family, friends, neighbours or employer
    about the debt; false_or_misleading = WHILE COLLECTING, misstated the amount owed, the debt's legal status
    or who they are (fake lawyer, police or government claims). Loan terms worse than promised at signing
    are NOT this - that is a dispute;
    contact_at_work_or_inconvenient_time = contacted the consumer at work after being told not to, or late at
    night / early morning; debt_not_validated = consumer asked for proof of the debt and did not get it.
- "distress": "low", "medium" or "high" financial/emotional distress expressed.
- "evidence": an EXACT quote copied from the complaint (max 20 words) supporting hardship_type; "" if none.

Placeholders like [REDACTED], [NAME], [PHONE] are masked personal data - ignore them.

{_EXAMPLES}

Return ONLY a JSON array with one object per complaint, in the same order, no extra text."""

# Fingerprint of the exact prompt text, stored with every model label so a run can always be traced
# to the prompt that produced it (the version name alone was not enough).
PROMPT_SHA = hashlib.sha1(PROMPT.encode("utf-8")).hexdigest()[:10]


def build_batch_prompt(items: list[tuple[str, str]], max_words: int = 400) -> str:
    """items = [(id, text), ...]; long narratives are truncated to max_words."""
    parts = [PROMPT, "\nCOMPLAINTS:"]
    for cid, text in items:
        words = str(text).split()
        t = " ".join(words[:max_words]) + (" ..." if len(words) > max_words else "")
        parts.append(f'\n### id: {cid}\n{t}')
    return "\n".join(parts)


def normalize(rec: dict) -> dict:
    """Coerce an LLM record onto the schema; anything off-schema becomes 'unclear'/'other'/[]."""
    out = {"id": str(rec.get("id", ""))}
    for k, allowed in FIELDS.items():
        v = str(rec.get(k, "")).strip().lower()
        out[k] = v if v in allowed else ("other" if k == "hardship_type" else
                                         "none" if k == "requested_remedy" else
                                         "unclear" if "unclear" in allowed else allowed[-1])
    for k, allowed in LIST_FIELDS.items():
        v = rec.get(k) or []
        if isinstance(v, str):
            v = [v]
        out[k] = sorted({str(x).strip().lower() for x in v} & set(allowed))
    d = str(rec.get("distress", "")).strip().lower()
    out["distress"] = d if d in {"low", "medium", "high"} else "medium"
    out["evidence"] = str(rec.get("evidence", ""))[:300]
    # deterministic consistency rules (the prompt states them; small models do not always follow)
    if out["hardship_type"] in NO_DURATION_TYPES:
        out["duration"] = "not_applicable"
    elif out["duration"] == "not_applicable":
        out["duration"] = "unclear"
    return out


def parse_response(text: str) -> list[dict]:
    t = text.strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[1].rsplit("```", 1)[0]
    try:
        data = json.loads(t)
    except json.JSONDecodeError:
        # small open models sometimes add a sentence around the JSON: keep the outermost [...] or {...}
        starts = [i for i in (t.find("["), t.find("{")) if i >= 0]
        end = max(t.rfind("]"), t.rfind("}"))
        if not starts or end < min(starts):
            raise
        data = json.loads(t[min(starts):end + 1])
    if isinstance(data, dict):
        data = data.get("items") or data.get("results") or [data]
    return [normalize(r) for r in data]
