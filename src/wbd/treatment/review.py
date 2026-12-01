"""Human-in-the-loop review log: every decision on every draft, append-only and tamper-evident.

Each line is one JSON record (case, signals, recommendation, draft, guardrail findings, reviewer,
decision, final text) plus the SHA-256 of the previous line, so any later edit or deletion breaks the
chain and verify() reports where. This is the audit trail a compliance reviewer or examiner asks for:
what the model said, what the person decided, and what was actually sent.
Decisions: approve (send as drafted) | edit (send the reviewer's text, re-checked by the guardrail) |
reject (nothing sent) | escalate (moved to a specialist queue).
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from wbd.guardrail.message import check_message

DECISIONS = {"approve", "edit", "reject", "escalate"}
GENESIS = "0" * 64


def _sha(line: str) -> str:
    return hashlib.sha256(line.encode("utf-8")).hexdigest()


class ReviewLog:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _last_hash(self) -> str:
        if not self.path.exists() or self.path.stat().st_size == 0:
            return GENESIS
        last = self.path.read_text(encoding="utf-8").rstrip("\n").split("\n")[-1]
        return _sha(last)

    def record(self, case_id: str, reviewer: str, decision: str, signals: dict, recommendation: dict,
               draft_text: str | None, final_text: str | None = None, note: str = "",
               lender: str = "", channel: str = "email", amounts: tuple = (), hardship: bool = False) -> dict:
        if decision not in DECISIONS:
            raise ValueError(f"decision must be one of {sorted(DECISIONS)}")
        if not reviewer:
            raise ValueError("a named reviewer is required")
        sent = {"approve": draft_text, "edit": final_text}.get(decision)
        findings = []
        if sent is not None:
            findings = [f.__dict__ for f in check_message(sent, lender, channel, amounts, hardship)]
            if findings:
                raise ValueError(f"message fails the guardrail and cannot be sent: {findings}")
        rec = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), "case_id": case_id,
               "reviewer": reviewer, "decision": decision, "signals": signals, "recommendation": recommendation,
               "draft": draft_text, "sent": sent, "note": note, "prev": self._last_hash()}
        line = json.dumps(rec, sort_keys=True, default=str)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
        return rec

    def verify(self) -> tuple[bool, int | None]:
        """(True, None) if the chain is intact, else (False, index of the first bad line)."""
        prev = GENESIS
        if not self.path.exists():
            return True, None
        for i, line in enumerate(self.path.read_text(encoding="utf-8").rstrip("\n").split("\n")):
            if not line:
                continue
            if json.loads(line).get("prev") != prev:
                return False, i
            prev = _sha(line)
        return True, None
