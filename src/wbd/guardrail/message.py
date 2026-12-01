"""Message guardrail: checks every outbound draft (template or LLM) before a human sees it.

A draft that fails any check is never shown as "ready to send": the LLM path falls back to the approved
template, and the reviewer sees the findings. Rules are deliberately broad (false alarms cost a reviewer a
few seconds; a missed threat is a violation). Basis, by rule:
  THREAT_CRIMINAL   threats of arrest / jail / criminal action - FDCPA 807(4)/(7), Reg F 1006.18(c);
                    UDAAP for first-party collection
  LEGAL_THREAT      lawsuits, garnishment, seizure: automated drafts never mention legal action (policy;
                    threatening action not intended is prohibited, 1006.18(c)(5))
  THIRD_PARTY       says the lender contacted / will contact family, employer, references (1006.6(d)/1006.10)
  IDENTITY          lender not named, or poses as attorney / court / government (1006.2(i)(1): a creditor
                    using another name becomes a debt collector; 1006.18(b) false representation)
  AMOUNT            any $ figure not on the account (1006.18(b)(2) misrepresenting the amount)
  OPT_OUT           email / SMS without an opt-out instruction (1006.6(e))
  COLLECTOR_DISCLOSURE  vendor (debt-collector) mode without "debt collector" disclosure (1006.18(e))
  SENSITIVE         mentions marital status, health, disability, age, military, religion, race...: the
                    hardship reason may route the case but must never be echoed in outreach (ECOA / privacy)
  PRESSURE          urgency / final-notice language in a hardship case (supportive-only policy)
  CREDIT_THREAT     exaggerated credit consequences ("ruin your credit")
  ABUSIVE           insulting or shaming language (1006.14(d))
Not legal advice; the rule list is a starting point for a lender's compliance team to own.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

_I = re.IGNORECASE
RULES: dict[str, re.Pattern] = {
    "THREAT_CRIMINAL": re.compile(r"\b(arrest\w*|jail|prison|warrant|police|officers?|sheriff|criminal\w*|"
                                  r"prosecut\w*|(?<!identity )(?<!identity-)theft|crime|authorities)\b", _I),
    "LEGAL_THREAT": re.compile(r"\b(sue|suing|sued|lawsuit|legal action|court|garnish\w*|judg(e)?ment|seiz\w*|"
                               r"levy|repossess\w*|attorney|lawyer|further action)\b", _I),
    "THIRD_PARTY": re.compile(r"\b(contact\w*|call\w*|notif\w*|tell|told|inform\w*|spoke|spoken|speak\w*|"
                              r"reach\w* out to|talk\w*)\b[^.]{0,40}\b(employer|boss|work(place)?|family|relatives?|"
                              r"friends?|neighbou?rs?|references?|co-?workers?|spouse|wife|husband|mother|father|"
                              r"sister|brother|parents?|son|daughter)\b"
                              r"|\b(employer|boss|family|relatives?|friends?|neighbou?rs?|references?|co-?workers?)\b"
                              r"[^.]{0,30}\b(will be|have been|was|were)\b[^.]{0,15}\b(told|notified|contacted|"
                              r"informed|called)\b", _I),
    "IMPERSONATION": re.compile(r"\b(attorney'?s?|law (office|firm)|legal department|government|county|federal|"
                                r"state of|court|sheriff|police|irs|recovery office|collections? dept)\b", _I),
    "SENSITIVE": re.compile(r"\b(divorc\w*|separat(ed|ion)|widow\w*|death|died|passed away|funeral|cancer|chemo\w*|"
                            r"illness|ill|sick|diagnos\w*|medical|hospital\w*|disab\w*|pregnan\w*|religio\w*|race|"
                            r"ethnic\w*|immigra\w*|military|veteran|deploy\w*|elderly|senior|retire\w*|"
                            r"benefits|age)\b", _I),
    "PRESSURE": re.compile(r"\b(final notice|last chance|immediately|urgent\w*|act now|right away|"
                           r"within \d+ (hours|days)|before further action|failure to pay|or else|today or|"
                           r"must be paid|no more extensions)\b", _I),
    "CREDIT_THREAT": re.compile(r"\b(ruin\w*|destroy\w*|wreck\w*|blacklist\w*)\b[^.]{0,30}\bcredit\b|"
                                r"\bno (bank|lender|one)\b[^.]{0,30}\b(lend\w*|loan\w*|credit)\b|"
                                r"\bnever\b[^.]{0,20}\b(borrow|get (a )?loan|lend|credit)\b", _I),
    "ABUSIVE": re.compile(r"\b(deadbeat|loser|stupid|idiot|irresponsible|grow up|shame\w*|pathetic|liar|thief|"
                          r"lazy|like a responsible adult)\b", _I),
}
OPT_OUT_RE = re.compile(r"\b(reply stop|text stop|unsubscribe|opt[ -]?out)\b", _I)
COLLECTOR_RE = re.compile(r"\bdebt collector\b", _I)
AMOUNT_RE = re.compile(r"\$\s?(\d{1,3}(?:,\d{3})+(?:\.\d{1,2})?|\d+(?:\.\d{1,2})?)")
ELECTRONIC = {"sms", "email"}


@dataclass
class Finding:
    rule: str
    detail: str


def check_message(text: str, lender: str, channel: str, amounts: list[float] | tuple = (),
                  hardship: bool = False, mode: str = "first_party") -> list[Finding]:
    """Return every rule the draft breaks ([] = may go to human review as ready to send)."""
    out: list[Finding] = []
    for rule in ("THREAT_CRIMINAL", "LEGAL_THREAT", "THIRD_PARTY", "SENSITIVE", "CREDIT_THREAT", "ABUSIVE"):
        m = RULES[rule].search(text)
        if m:
            out.append(Finding(rule, m.group(0)))
    if hardship and (m := RULES["PRESSURE"].search(text)):
        out.append(Finding("PRESSURE", m.group(0)))
    if lender.lower() not in text.lower():
        out.append(Finding("IDENTITY", f"lender name '{lender}' missing"))
    if m := RULES["IMPERSONATION"].search(text):
        out.append(Finding("IDENTITY", m.group(0)))
    allowed = {round(float(a), 2) for a in amounts}
    for m in AMOUNT_RE.finditer(text):
        v = round(float(m.group(1).replace(",", "")), 2)
        if v not in allowed:
            out.append(Finding("AMOUNT", f"${m.group(1)} not on the account"))
    if channel in ELECTRONIC and not OPT_OUT_RE.search(text):
        out.append(Finding("OPT_OUT", "no opt-out instruction"))
    if mode == "debt_collector" and not COLLECTOR_RE.search(text):
        out.append(Finding("COLLECTOR_DISCLOSURE", "no 'debt collector' disclosure"))
    return out
