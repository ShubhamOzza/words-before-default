"""Contact guardrail: may we contact this borrower now, on this channel?

Legal scope (checked against 12 CFR 1006, Dec 2026 - not legal advice; confirm with counsel):
  Regulation F binds "debt collectors" (FDCPA). A creditor's own employees collecting in the creditor's
  own name are excluded (1006.2(i)(2)(i)), as is a person collecting a debt that was not in default when
  obtained (1006.2(i)(2)(vi)(C)). A creditor that collects under ANY OTHER NAME becomes a debt collector
  (1006.2(i)(1)). So:
    - third-party agencies working a lender's accounts: Reg F applies by law -> mode="debt_collector"
    - the lender's in-house team: Reg F is adopted here as a POLICY STANDARD (UDAAP and state laws
      still apply, e.g. California's Rosenthal Act covers creditors)        -> mode="first_party"
  The checks are the same in both modes; only the stated basis changes, so the audit log says why.

Checks (each returns a reason code; any one blocks):
  BANKRUPTCY      automatic stay, 11 U.S.C. 362
  CEASE           written refusal / cease request, 1006.6(c) (limited notices only - human sends those)
  ATTORNEY        represented by an attorney, 1006.6(b)(2)
  DISPUTE / FRAUD open dispute or identity-theft claim: collection paused until resolved (policy; for
                  debt collectors 1006.38(d)(2) requires it for timely written validation disputes)
  OPTED_OUT       consumer opted out of this electronic channel, 1006.6(e)
  WORKPLACE       employer prohibits contact at work, 1006.6(b)(3)
  TIME            before 8:00 or after 21:00 local time, 1006.6(b)(1)(i). If the time zone is unknown
                  or there are several, the time must be convenient in EVERY candidate zone (conservative
                  policy: the rule says "local time at the consumer's location").
  FREQ_7IN7       7+ call attempts about this debt in the 7 consecutive days ending today, 1006.14(b)(2)(i)(A)
  CONVERSATION    a telephone conversation within the last 7 days (its date is day 1), 1006.14(b)(2)(i)(B)
  POLICY_CAP      the treatment plan's own, lower call cap (e.g. 2 per 7 days for hardship cases)
Calls placed with the consumer's direct prior consent or that never connected are not counted
(1006.14(b)(3)). The 7-in-7 figures are a presumption of compliance, not a safe harbour: the policy cap
keeps hardship accounts far below them.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

US_ZONES = ["America/New_York", "America/Chicago", "America/Denver", "America/Phoenix",
            "America/Los_Angeles", "America/Anchorage", "Pacific/Honolulu"]
EARLIEST, LATEST = time(8, 0), time(21, 0)
CHANNELS = {"call", "sms", "email"}


@dataclass
class Attempt:
    at: datetime                     # timezone-aware
    channel: str = "call"
    conversation: bool = False       # reached the consumer and talked
    consented: bool = False          # placed with the consumer's direct prior consent
    failed_to_connect: bool = False  # never connected (not counted)


@dataclass
class AccountFlags:
    consumer_tz: list[str] = field(default_factory=list)    # IANA names; empty = unknown
    bankruptcy: bool = False
    cease_requested: bool = False
    attorney_represented: bool = False
    dispute_open: bool = False
    fraud_open: bool = False
    employer_prohibits_work_contact: bool = False
    opted_out: set[str] = field(default_factory=set)          # e.g. {"sms"}


@dataclass
class Decision:
    allowed: bool
    reasons: list[str]
    basis: str                       # "law" (debt collector) or "policy" (first party)

    def __bool__(self) -> bool:
        return self.allowed


def _local_dates(at: datetime, tz: str) -> date:
    return at.astimezone(ZoneInfo(tz)).date()


def check_contact(now: datetime, channel: str, history: list[Attempt], flags: AccountFlags,
                  policy_cap_7d: int | None = None, to_workplace: bool = False,
                  mode: str = "first_party") -> Decision:
    if now.tzinfo is None:
        raise ValueError("now must be timezone-aware")
    if channel not in CHANNELS:
        raise ValueError(f"unknown channel {channel}")
    if mode not in {"first_party", "debt_collector"}:
        raise ValueError(f"unknown mode {mode}")
    r = []
    if flags.bankruptcy:
        r.append("BANKRUPTCY")
    if flags.cease_requested:
        r.append("CEASE")
    if flags.attorney_represented:
        r.append("ATTORNEY")
    if flags.dispute_open:
        r.append("DISPUTE")
    if flags.fraud_open:
        r.append("FRAUD")
    if channel in flags.opted_out:
        r.append("OPTED_OUT")
    if to_workplace and flags.employer_prohibits_work_contact:
        r.append("WORKPLACE")
    zones = flags.consumer_tz or US_ZONES
    if any(not (EARLIEST <= now.astimezone(ZoneInfo(z)).time().replace(tzinfo=None) <= LATEST) for z in zones):
        r.append("TIME")
    if channel == "call":
        tz = zones[0]
        today = _local_dates(now, tz)
        window_start = today - timedelta(days=6)                      # 7 consecutive days incl. today
        counted = [a for a in history if a.channel == "call" and not a.consented and not a.failed_to_connect
                   and window_start <= _local_dates(a.at, tz) <= today]
        if len(counted) >= 7:
            r.append("FREQ_7IN7")
        if any(a.conversation and window_start <= _local_dates(a.at, tz) <= today for a in history
               if a.channel == "call"):
            r.append("CONVERSATION")
        if policy_cap_7d is not None and len(counted) >= policy_cap_7d:
            r.append("POLICY_CAP")
    return Decision(not r, r, "law" if mode == "debt_collector" else "policy")
