"""PII masking applied to all borrower text before it reaches an LLM, a log or the app.

Design choices:
- Mask identifiers and contact details (email, phone, SSN, card/account numbers,
  URLs, street addresses, self-stated names).
- KEEP dollar amounts, dates and plain numbers like "3 kids" or "2 weeks": they
  carry the hardship signal (income timing, size of the shortfall).
- Normalise existing redactions (CFPB's XXXX, {$...}) to one tag.
Rule-based on purpose: deterministic, auditable, testable, and no text leaves
the machine to be masked. Its known gap (names not introduced by a cue such as
"my name is") is covered by the LLM provider's no-retention setting and by
testing on a hand-checked sample.
"""
from __future__ import annotations

import re
from collections import Counter

# Order matters: more specific patterns run first.
_RULES: list[tuple[str, re.Pattern[str]]] = [
    ("EMAIL", re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")),
    ("URL", re.compile(r"\b(?:https?://|www\.)\S+", re.I)),
    ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    # 13-19 digit card numbers, optionally grouped by spaces or dashes
    ("CARD", re.compile(r"\b(?:\d[ -]?){12,18}\d\b")),
    ("PHONE", re.compile(r"(?<![\w$])(?:\+?1[ .-]?)?\(?\d{3}\)?[ .-]?\d{3}[ .-]?\d{4}\b")),
    # account / loan / routing numbers: a cue word followed by 6+ digits
    ("ACCOUNT", re.compile(
        r"\b((?:account|acct|loan|routing|reference|ref|member|customer|case|application|app)"
        r"\s*(?:number|no\.?|num|#|id)?(?:\s+(?:is|was))?\s*[:#]?\s*)\d[\d-]{5,}\b", re.I)),
    ("ADDRESS", re.compile(
        r"\b\d{1,6}\s+(?:[A-Z][a-z]+\s){1,3}"
        r"(?:Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|Drive|Dr|Lane|Ln|Court|Ct|Way|Place|Pl|Circle|Cir)\b\.?"
        # motorcycle models ("Road King", "Street Glide", "Street Bob") are not addresses
        r"(?!\s+(?:King|Glide|Bob|Rod|Classic|Triple|Twin|Scrambler)\b)")),
    # names introduced by a cue: "my name is John A. Smith", "Dear Julia", "Mr. Brown"
    ("NAME", re.compile(
        r"\b((?i:my name is|name is|this is|i am|i'm|signed,?|sincerely,?|regards,?|"
        r"thanks,|thank you,|dear|hi|hello)\s+)"
        r"[A-Z][a-z'’-]+(?:\s+[A-Z]\.)?(?:\s+(?:&|and)\s+[A-Z][a-z'’-]+)?"
        r"(?:\s+[A-Z][a-z'’-]+)?\b")),
    ("NAME", re.compile(r"\b((?:Mr|Mrs|Ms|Miss|Dr)\.?\s+)[A-Z][a-z'’-]+\b")),
]

_CFPB_REDACTION = re.compile(r"\b(?:X{2,}[/-]?)+X*\b|\{\$[^}]*\}")
# ZIP+4 anywhere, or a 5-digit ZIP right after a state code ("Orlando, FL 32835").
# Bare 5-digit numbers are left alone: they are often amounts.
_ZIP = re.compile(r"\b\d{5}-\d{4}\b|(?<=\b[A-Z]{2} )\d{5}\b")

# Words after "I am" that start a sentence rather than a name.
_NOT_NAMES = {"Not", "The", "So", "Very", "Now", "Still", "Currently", "Unable", "Writing",
              "Trying", "Asking", "Requesting", "Getting", "Going", "Being", "In", "On",
              "A", "An", "Also", "Just", "Only", "Disabled", "Unemployed", "Retired",
              "Single", "Married", "Filing", "Hoping", "Looking", "Working", "Able",
              "There", "All", "Everyone", "Sir", "Madam", "Lending", "Lender", "Investors",
              "Investor", "Prosper", "Team", "Again", "For", "To", "Thank", "My", "I", "We"}


def _sub_keep_prefix(tag: str, pattern: re.Pattern[str], text: str, counts: Counter) -> str:
    def repl(m: re.Match[str]) -> str:
        if tag == "NAME":
            name = m.group(0)[len(m.group(1)):].split()[0]
            if name in _NOT_NAMES:
                return m.group(0)
        counts[tag] += 1
        prefix = m.group(1) if pattern.groups else ""
        return f"{prefix}[{tag}]"
    return pattern.sub(repl, text)


def mask(text: str | None, return_counts: bool = False):
    """Return text with PII replaced by [TAG] placeholders (optionally with counts)."""
    counts: Counter = Counter()
    if not isinstance(text, str) or not text:
        return ("", counts) if return_counts else ""
    out = _CFPB_REDACTION.sub("[REDACTED]", text)
    out = _ZIP.sub("[ZIP]", out)
    for tag, pattern in _RULES:
        out = _sub_keep_prefix(tag, pattern, out, counts)
    out = re.sub(r"(?:\[REDACTED\][\s/,-]*){2,}", "[REDACTED] ", out).strip()
    return (out, counts) if return_counts else out
