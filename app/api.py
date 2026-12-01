"""Words Before Default - collections triage API (FastAPI).

Endpoints
  GET  /health          models loaded?
  POST /triage          borrower message (+ account) -> signals, recommendation, guardrail-checked draft
  POST /check-contact   may we contact this borrower now, on this channel? (Reg F standard)
  POST /check-message   does an outbound draft break any guardrail rule?
  POST /review          record a named reviewer's decision (append-only, hash-chained log)
  GET  /review/verify   is the review log intact?
  GET  /monitor         live drift check: hardship and low-confidence shares vs the reference band

Privacy: the borrower's message is PII-masked before the model sees it and is never written to disk or
logs; the review log stores signals, the recommendation and the outbound text only. Research prototype on
public data: do not submit real borrower data.
"""
from __future__ import annotations

import os
from collections import deque
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from wbd.guardrail.contact import AccountFlags, Attempt, check_contact
from wbd.guardrail.message import check_message
from wbd.treatment import drafts as DR
from wbd.monitoring.monitor import live_summary
from wbd.treatment.policy import LOW_CONFIDENCE, TREATMENTS, Account, recommend
from wbd.treatment.review import ReviewLog

MAX_CHARS = 5000
SEEN: deque[dict] = deque(maxlen=10_000)      # per-message signal summaries for /monitor (no text, in memory)
REVIEW_LOG = Path(os.environ.get("WBD_REVIEW_LOG", "/tmp/wbd_review_log.jsonl"))
DISCLAIMER = ("Research prototype trained on public CFPB complaints. Recommendations are decision support: "
              "a person approves every message. Not legal advice.")

app = FastAPI(title="Words Before Default - collections triage API", version="1.0",
              description=__doc__)


@lru_cache(maxsize=1)
def extractor():
    from wbd.treatment.signals import Extractor
    return Extractor()


class AccountIn(BaseModel):
    amount_due: float = Field(250.0, ge=0, le=1_000_000)
    due_date: str = Field("Dec 5", max_length=40)
    days_past_due: int = Field(15, ge=0, le=3650)
    lender: str = Field("Acme Lending", min_length=2, max_length=80)
    channel: Literal["email", "sms"] = "email"


class TriageIn(BaseModel):
    text: str = Field(..., min_length=1, max_length=MAX_CHARS)
    account: AccountIn = AccountIn()


class AttemptIn(BaseModel):
    at: datetime
    channel: Literal["call", "sms", "email"] = "call"
    conversation: bool = False
    consented: bool = False
    failed_to_connect: bool = False


class FlagsIn(BaseModel):
    consumer_tz: list[str] = []
    bankruptcy: bool = False
    cease_requested: bool = False
    attorney_represented: bool = False
    dispute_open: bool = False
    fraud_open: bool = False
    employer_prohibits_work_contact: bool = False
    opted_out: list[Literal["call", "sms", "email"]] = []


class ContactIn(BaseModel):
    now: datetime
    channel: Literal["call", "sms", "email"]
    history: list[AttemptIn] = []
    flags: FlagsIn = FlagsIn()
    policy_cap_7d: int | None = Field(None, ge=0, le=7)
    to_workplace: bool = False
    mode: Literal["first_party", "debt_collector"] = "first_party"


class MessageIn(BaseModel):
    text: str = Field(..., min_length=1, max_length=MAX_CHARS)
    lender: str = Field(..., min_length=2, max_length=80)
    channel: Literal["email", "sms", "call_script"] = "email"
    amounts: list[float] = []
    hardship: bool = False
    mode: Literal["first_party", "debt_collector"] = "first_party"


class ReviewIn(BaseModel):
    case_id: str = Field(..., min_length=1, max_length=64)
    reviewer: str = Field(..., min_length=1, max_length=64)
    decision: Literal["approve", "edit", "reject", "escalate"]
    signals: dict = {}
    recommendation: dict = {}
    draft_text: str | None = Field(None, max_length=MAX_CHARS)
    final_text: str | None = Field(None, max_length=MAX_CHARS)
    note: str = Field("", max_length=500)
    lender: str = "Acme Lending"
    channel: Literal["email", "sms"] = "email"
    amounts: list[float] = []
    hardship: bool = False


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "models_loaded": extractor.cache_info().currsize > 0}


@app.post("/triage")
def triage(body: TriageIn) -> dict:
    acc = Account(**body.account.model_dump())
    s = extractor().extract([body.text])[0]
    rec = recommend(s, acc)
    hardship = s.hardship_group == "hardship"
    SEEN.append({"hardship": hardship, "low_conf": s.confidence.get("hardship_group", 1.0) < LOW_CONFIDENCE,
                 "specialist": rec.needs_specialist})          # signals only - never the text
    d = DR.draft(rec, acc, hardship=hardship)
    return {"signals": s.to_dict(), "recommendation": rec.to_dict(),
            "treatment_description": TREATMENTS[rec.treatment],
            "draft": {"text": d.text, "source": d.source, "kind": DR.draft_kind(rec),
                      "guardrail_findings": [f.__dict__ for f in d.findings],
                      "amounts": DR.amounts_for(rec, acc), "hardship": hardship},
            "disclaimer": DISCLAIMER}


@app.post("/check-contact")
def contact(body: ContactIn) -> dict:
    if body.now.tzinfo is None:
        raise HTTPException(422, "now must include a time-zone offset")
    flags = AccountFlags(**{**body.flags.model_dump(), "opted_out": set(body.flags.opted_out)})
    history = [Attempt(**a.model_dump()) for a in body.history]
    try:
        d = check_contact(body.now, body.channel, history, flags, body.policy_cap_7d, body.to_workplace, body.mode)
    except Exception as e:                                       # unknown time zone etc.
        raise HTTPException(422, str(e)) from e
    return {"allowed": d.allowed, "reasons": d.reasons, "basis": d.basis}


@app.post("/check-message")
def message(body: MessageIn) -> dict:
    f = check_message(body.text, body.lender, body.channel, body.amounts, body.hardship, body.mode)
    return {"ok": not f, "findings": [x.__dict__ for x in f]}


@app.post("/review")
def review(body: ReviewIn) -> dict:
    try:
        rec = ReviewLog(REVIEW_LOG).record(
            body.case_id, body.reviewer, body.decision, body.signals, body.recommendation, body.draft_text,
            final_text=body.final_text, note=body.note, lender=body.lender, channel=body.channel,
            amounts=tuple(body.amounts), hardship=body.hardship)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    return {"recorded": True, "sent": rec["sent"], "ts": rec["ts"]}


@app.get("/monitor")
def monitor() -> dict:
    return live_summary(list(SEEN))


@app.get("/review/verify")
def verify() -> dict:
    ok, bad = ReviewLog(REVIEW_LOG).verify()
    n = len(REVIEW_LOG.read_text(encoding="utf-8").splitlines()) if REVIEW_LOG.exists() else 0
    return {"intact": ok, "first_bad_line": bad, "records": n}
