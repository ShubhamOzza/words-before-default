"""Outreach drafts: approved templates, with an optional LLM rewrite that must pass the guardrail.

Design choices:
  - Templates are the default and the fallback: plain language, supportive, no amounts the account does
    not have, no mention of WHY the borrower is struggling (the reason routes the case; it is never echoed).
  - The optional LLM rewrite sees ONLY the template, the treatment name and the channel - never the
    borrower's message, name or account number - so no personal data leaves the system (this matters on a
    free API tier, where prompts may be used to improve the provider's models).
  - Every draft (template or LLM) goes through wbd.guardrail.message; an LLM draft with any finding is
    discarded and the template is used. A human approves every message before it is sent.
  - cease_review has no automated draft: after a stop-contact request a person decides what, if anything,
    may still be sent (Reg F 1006.6(c)(2) allows only limited notices).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Callable

from wbd.guardrail.message import Finding, check_message
from wbd.treatment.policy import Account, Recommendation

OPT_OUT = {"sms": "Reply STOP to opt out.", "email": "To stop these emails, reply UNSUBSCRIBE."}
TEMPLATES = {
    "payment_reminder": "Hi, this is {lender}. A payment of ${amount} is due on {due}. You can pay from your "
                        "account page, or reply if you would like to talk about options.",
    "payment_link": "Hi, this is {lender}. Thanks for letting us know you want to pay. You can pay the ${amount} "
                    "from your account page at any time, and reply if you need a different date.",
    "options_menu": "Hi, this is {lender}. Thank you for telling us things are hard right now. We have options "
                    "that may help: a lower monthly payment, a new due date, or a short pause. Reply with what "
                    "suits you, and roughly how long you expect this to last, and we will set it up together.",
    "due_date_change": "Hi, this is {lender}. We can move your due date so it lines up with when you are paid. "
                       "Reply with the date that suits you best and we will update your account.",
    "payment_plan": "Hi, this is {lender}. Thank you for reaching out. We can set up a plan with a lower monthly "
                    "payment for a while. Reply and a member of our team will agree the details with you.",
    "hardship_pause": "Hi, this is {lender}. Thank you for telling us. We can pause your payments for 30 days while "
                      "a member of our support team works out a plan with you. Reply to confirm.",
    "fee_review": "Hi, this is {lender}. We have received your request about fees and interest. A member of our "
                  "team will review it and write back to you.",
    "settlement_review": "Hi, this is {lender}. We have received your request to settle this account. A member of "
                         "our team will review it and write back to you with what we can offer.",
    "refusal_review": "Hi, this is {lender}. We have received your message. A member of our team will read it and "
                      "get back to you.",
    "fix_error": "Hi, this is {lender}. Thank you for reporting a problem with your account. We have paused "
                 "collection while our team looks into it, and we will write to you with what we find.",
    "dispute_review": "Hi, this is {lender}. We have received your dispute. We have paused collection on this "
                      "account while our team reviews it, and we will write to you with what we find.",
    "fraud_investigation": "Hi, this is {lender}. Thank you for reporting this. We have opened an identity-theft "
                           "review and paused collection while we investigate. You do not need to pay while the "
                           "review is open.",
    "acknowledgment": "Hi, this is {lender}. Thank you for your message. A member of our team is reviewing it and "
                      "will get back to you. We will not ask you for a payment before then.",
}
NO_DRAFT = {"cease_review"}
# When a person must check the case first, never pre-write a request for money: the draft is a neutral
# acknowledgment instead (the specialist picks the real treatment).
PAYMENT_ASKS = {"payment_reminder", "payment_link"}
CHECK_FIRST = {"possible_contest", "possible_stop_request", "compliance_review", "low_confidence",
               "refusal_review", "send_validation_information"}


def draft_kind(rec: Recommendation) -> str:
    if rec.treatment in PAYMENT_ASKS and (CHECK_FIRST & set(rec.escalations) or rec.route != "standard"):
        return "acknowledgment"
    return rec.treatment


@dataclass
class Draft:
    text: str | None
    source: str                                   # "template" | "llm" | "none"
    findings: list[Finding] = field(default_factory=list)
    llm_rejected: list[Finding] = field(default_factory=list)


def amounts_for(rec: Recommendation, account: Account) -> list[float]:
    return [account.amount_due]


def template(rec: Recommendation, account: Account) -> str | None:
    if rec.treatment in NO_DRAFT:
        return None
    body = TEMPLATES[draft_kind(rec)].format(lender=account.lender, amount=f"{account.amount_due:,.2f}",
                                           due=account.due_date)
    return f"{body} {OPT_OUT[account.channel]}" if account.channel in OPT_OUT else body


LLM_PROMPT = """Rewrite this message from a lender to a borrower so it reads warmly and naturally.
Rules: keep every dollar amount and date exactly as written; keep the lender name "{lender}"; keep the
opt-out sentence word for word; do not add deadlines, urgency, legal or credit consequences; do not mention
any reason for the borrower's situation; at most 70 words. Return only the message.
Treatment: {treatment}. Channel: {channel}.
Message: {text}"""


def draft(rec: Recommendation, account: Account, hardship: bool,
          llm: Callable[[str], str] | None = None) -> Draft:
    base = template(rec, account)
    if base is None:
        return Draft(None, "none")
    amounts = amounts_for(rec, account)
    base_findings = check_message(base, account.lender, account.channel, amounts, hardship)
    if llm is None:
        return Draft(base, "template", base_findings)
    try:
        text = llm(LLM_PROMPT.format(lender=account.lender, treatment=rec.treatment, channel=account.channel,
                                     text=base)).strip()
    except Exception as e:                       # network / quota errors: fall back, never block the queue
        return Draft(base, "template", base_findings, [Finding("LLM_ERROR", str(e)[:200])])
    f = check_message(text, account.lender, account.channel, amounts, hardship)
    if f or not text:
        return Draft(base, "template", base_findings, f or [Finding("LLM_EMPTY", "")])
    return Draft(text, "llm", [])


def gemini(model: str | None = None) -> Callable[[str], str]:
    """Free-tier Gemini backend. Needs GOOGLE_API_KEY in the environment (never in code or chat)."""
    import google.generativeai as genai
    key = os.environ.get("GOOGLE_API_KEY")
    if not key:
        raise RuntimeError("GOOGLE_API_KEY is not set; templates will be used")
    genai.configure(api_key=key)
    m = genai.GenerativeModel(model or os.environ.get("WBD_GEMINI_MODEL", "gemini-2.5-flash"))
    return lambda prompt: m.generate_content(prompt).text
