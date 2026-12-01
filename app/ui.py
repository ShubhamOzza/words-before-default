"""Words Before Default - reviewer console (Streamlit). Talks to the FastAPI service (app/api.py)."""
from __future__ import annotations

import os
import uuid
from datetime import date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx
import streamlit as st

from wbd.treatment.examples import EXAMPLES

API = os.environ.get("WBD_API_URL", "http://127.0.0.1:8000")
FIG = Path(__file__).resolve().parents[1] / "reports" / "figures"
ZONES = ["Unknown", "America/New_York", "America/Chicago", "America/Denver", "America/Phoenix",
         "America/Los_Angeles", "America/Anchorage", "Pacific/Honolulu"]

ROUTE = {"standard": "Standard queue",
         "hardship_specialist": "Hardship specialist", "cease_review": "Stop-contact review",
         "servicing_team": "Servicing team (account error)", "dispute_team": "Dispute team",
         "fraud_team": "Fraud / identity-theft team"}
ESC = {"compliance_review": "Compliance reviews collector conduct",
       "send_validation_information": "Send debt validation information",
       "possible_contest": "May be disputing the debt: check before any collection message",
       "possible_stop_request": "May have asked us to stop contact: no calls until confirmed",
       "cease_review": "Stop-contact request: confirm before any further contact",
       "low_confidence": "Model unsure: a person checks the reading",
       "vulnerability_care": "Vulnerable borrower: specialist handling",
       "scra_check": "Check Servicemembers Civil Relief Act protections",
       "language_support": "Offer language support",
       "remedy_review": "Review the borrower's request (fees / settlement)",
       "refusal_review": "Borrower declines to pay: a person reads why"}
RESTRICT = {"written_channel_only": "Written channels only", "no_third_party_contact": "No third-party contact",
            "no_workplace_contact": "No contact at work", "safe_channel_only": "Safe channel only"}
CONTACT_REASON = {
    "BANKRUPTCY": "Bankruptcy on file: automatic stay (11 U.S.C. 362)",
    "CEASE": "Written stop-contact / refusal on file (12 CFR 1006.6(c))",
    "ATTORNEY": "Represented by an attorney (1006.6(b)(2))",
    "DISPUTE": "Open dispute: collection paused until resolved",
    "FRAUD": "Open identity-theft claim: collection paused",
    "OPTED_OUT": "Borrower opted out of this channel (1006.6(e))",
    "WORKPLACE": "Employer prohibits contact at work (1006.6(b)(3))",
    "TIME": "Outside 8 a.m.-9 p.m. at the borrower's location (1006.6(b)(1)(i))",
    "FREQ_7IN7": "7 call attempts already in 7 days (1006.14(b)(2))",
    "CONVERSATION": "Spoke by phone within the last 7 days (1006.14(b)(2))",
    "POLICY_CAP": "Treatment plan's own lower call cap reached"}
RULE = {"THREAT_CRIMINAL": "Threat of arrest, jail or criminal action",
        "LEGAL_THREAT": "Mentions lawsuits, garnishment or seizure",
        "THIRD_PARTY": "Says family, employer or others were / will be told",
        "IDENTITY": "Lender not named, or poses as attorney / court / government",
        "AMOUNT": "Dollar amount not on the account", "OPT_OUT": "Email / SMS without an opt-out instruction",
        "COLLECTOR_DISCLOSURE": "Agency message without the debt-collector disclosure",
        "SENSITIVE": "Mentions a sensitive personal fact (health, marital status, age...)",
        "PRESSURE": "Urgency or final-notice language in a hardship case",
        "CREDIT_THREAT": "Exaggerated credit consequences", "ABUSIVE": "Insulting or shaming language"}


def call(method: str, path: str, **kw):
    try:
        r = httpx.request(method, f"{API}{path}", timeout=120, **kw)
    except httpx.HTTPError as e:
        st.error(f"The API is not reachable ({e.__class__.__name__}). It may still be starting - retry in a minute.")
        st.stop()
    return r


def nice(x: str) -> str:
    return x.replace("_", " ")


st.set_page_config(page_title="Words Before Default", page_icon=None, layout="wide")
st.title("Words Before Default")
st.caption("Hardship-aware collections triage for near-prime installment lending. Research prototype trained on "
           "public CFPB complaints. Use the synthetic examples - do not paste real borrower data.")

tab_triage, tab_contact, tab_msg, tab_mon, tab_about = st.tabs(
    ["Triage a message", "Contact check", "Message check", "Monitoring", "How it works and limits"])

# --------------------------------------------------------------------------- triage
with tab_triage:
    left, right = st.columns([2, 3], gap="large")
    with left:
        ex = st.selectbox("Synthetic example", list(EXAMPLES) + ["Write my own"])
        text = st.text_area("Borrower message", value="" if ex == "Write my own" else EXAMPLES[ex], height=170,
                            max_chars=5000)
        with st.expander("Account (synthetic)"):
            c1, c2 = st.columns(2)
            amount = c1.number_input("Amount due ($)", 0.0, 100000.0, 250.0, step=10.0)
            due = c2.text_input("Due date", "Dec 5")
            dpd = c1.number_input("Days past due", 0, 3650, 15)
            channel = c2.selectbox("Draft channel", ["email", "sms"])
            lender = st.text_input("Lender name used in drafts", "Acme Lending")
        if st.button("Read message", type="primary", disabled=not text.strip()):
            r = call("POST", "/triage", json={"text": text, "account": {
                "amount_due": amount, "due_date": due, "days_past_due": dpd, "lender": lender, "channel": channel}})
            if r.status_code != 200:
                st.error(r.text)
            else:
                st.session_state["triage"] = r.json()
                st.session_state["case_id"] = uuid.uuid4().hex[:10]
                st.session_state["acct"] = {"lender": lender, "channel": channel}
                st.session_state.pop("review_result", None)

    with right:
        res = st.session_state.get("triage")
        if not res:
            st.info("Pick an example and press **Read message**.")
        else:
            s, rec, d = res["signals"], res["recommendation"], res["draft"]
            conf = s["confidence"]
            st.subheader("What the message says")
            m1, m2, m3 = st.columns(3)
            m1.metric("Situation", nice(s["hardship_group"]), f"{conf.get('hardship_group', 0):.0%} confident",
                      delta_color="off")
            m2.metric("Cause / claim", nice(s["hardship_type"]))
            m3.metric("Ability to pay", nice(s["ability_to_pay"]))
            st.write(f"Intent: **{nice(s['intent_to_pay'])}** · Asks for: **{nice(s['requested_remedy'])}** · "
                     f"Distress: **{s['distress']}**")
            if s["reg_f_concern"]:
                st.write("Reports collector conduct: " + ", ".join(f"**{nice(x)}**" for x in s["reg_f_concern"]))
            if s["vulnerability"]:
                st.write("Vulnerability indicators: " + ", ".join(f"**{nice(x)}**" for x in s["vulnerability"]))

            st.subheader("Recommended handling")
            who = ("a specialist checks the flags below before anything is sent"
                   if rec["needs_specialist"] and rec["route"] == "standard" else
                   "a specialist handles this case" if rec["needs_specialist"] else
                   "a reviewer approves the draft")
            st.markdown(f"**{ROUTE[rec['route']]}** — {who}")
            if d["kind"] == "acknowledgment":
                st.write("Treatment: **on hold until a person checks the flags below** "
                         f"(planned if all clear: {res['treatment_description'].lower()})")
            else:
                st.write(f"Treatment: **{res['treatment_description']}**")
            if rec["alternatives"]:
                st.write("Alternatives to offer: " + ", ".join(nice(a) for a in rec["alternatives"]))
            cols = st.columns(3)
            cols[0].metric("Call attempts allowed / 7 days", rec["call_cap_7d"])
            cols[1].metric("Collection on hold", "Yes" if rec["collection_paused"] else "No")
            cols[2].metric("Payment pause", f"{rec['pause_days']} days" if rec["pause_days"] else "None")
            for e in rec["escalations"]:
                st.warning(ESC.get(e, nice(e)))
            for b in rec["banners"]:
                st.warning(b)
            if rec["restrictions"]:
                st.write("Restrictions: " + ", ".join(RESTRICT.get(x, nice(x)) for x in rec["restrictions"]))
            with st.expander("Why"):
                for reason in rec["reasons"]:
                    st.write("- " + reason)
                st.caption("Supportive-only rule: the message can lower contact pressure, never raise it. "
                           f"Clamps applied: {len(rec['supportive_clamps'])}.")

            st.subheader("Draft for approval")
            if d["text"] is None:
                st.info("No automated draft: after a stop-contact request a person decides what may still be sent.")
            else:
                st.caption("Neutral acknowledgment - a person checks the case first." if d["kind"] == "acknowledgment"
                           else f"Template: {nice(d['kind'])}. Guardrail: "
                                f"{'passed' if not d['guardrail_findings'] else 'FAILED'}")
                edited = st.text_area("Message", d["text"], height=130, key=f"draft_{st.session_state['case_id']}")
                reviewer = st.text_input("Reviewer name", key="reviewer")
                b1, b2, b3, b4 = st.columns(4)
                clicked = {"approve": b1.button("Approve"), "edit": b2.button("Send edited"),    # draw all four
                           "reject": b3.button("Reject"), "escalate": b4.button("Escalate")}  # every rerun
                decision = next((k for k, v in clicked.items() if v), None)
                if decision:
                    if not reviewer.strip():
                        st.error("Enter your name: every decision is logged against a named reviewer.")
                    else:
                        acct = st.session_state["acct"]
                        r = call("POST", "/review", json={
                            "case_id": st.session_state["case_id"], "reviewer": reviewer, "decision": decision,
                            "signals": s, "recommendation": rec, "draft_text": d["text"],
                            "final_text": edited if decision == "edit" else None, "lender": acct["lender"],
                            "channel": acct["channel"], "amounts": d["amounts"], "hardship": d["hardship"]})
                        st.session_state["review_result"] = (r.status_code, r.json())
                rr = st.session_state.get("review_result")
                if rr:
                    code, body = rr
                    if code == 200:
                        st.success(f"Logged ({body['ts']}). " + ("Message would be sent." if body["sent"] else
                                                                  "Nothing sent."))
                    else:
                        st.error("Blocked by the guardrail: " + str(body.get("detail")))
                v = call("GET", "/review/verify").json()
                st.caption(f"Review log: {v['records']} decisions this session, hash chain "
                           f"{'intact' if v['intact'] else 'BROKEN at line ' + str(v['first_bad_line'])}. "
                           "The borrower's message is never stored.")

# --------------------------------------------------------------------------- contact check
with tab_contact:
    st.write("Would a contact attempt be allowed right now? Reg F limits are applied as the policy standard for "
             "in-house collection and as law for third-party agencies.")
    c1, c2, c3 = st.columns(3)
    tz = c1.selectbox("Borrower time zone", ZONES, index=2)
    day = c1.date_input("Date", date(2026, 12, 1))
    at = c1.time_input("Local time", time(12, 0), step=900)
    ch = c2.selectbox("Channel", ["call", "sms", "email"])
    n_calls = c2.number_input("Call attempts in the last 7 days", 0, 20, 2)
    talk = c2.selectbox("Last phone conversation", ["None in the last 7 days"] + [f"{k} days ago" for k in range(0, 7)])
    cap = c2.number_input("Treatment plan call cap (0 = none set)", 0, 7, 3)
    mode = c3.radio("Who is contacting", ["first_party", "debt_collector"],
                    format_func=lambda m: "Lender's own team" if m == "first_party" else "Third-party agency")
    flags = {k: c3.checkbox(lbl) for k, lbl in [
        ("bankruptcy", "Bankruptcy on file"), ("cease_requested", "Written stop-contact request"),
        ("attorney_represented", "Represented by an attorney"), ("dispute_open", "Open dispute"),
        ("fraud_open", "Open identity-theft claim"), ("employer_prohibits_work_contact", "Employer prohibits work contact")]}
    work = c3.checkbox("This contact is at the workplace")
    opted = c3.multiselect("Opted out of", ["sms", "email"])
    if st.button("Check contact", type="primary"):
        zone = ZoneInfo("America/Chicago" if tz == "Unknown" else tz)
        now = datetime.combine(day, at, tzinfo=zone)
        hist = [{"at": (now - timedelta(days=i % 6, hours=2)).isoformat(), "channel": "call"} for i in range(n_calls)]
        if talk != "None in the last 7 days":
            hist.append({"at": (now - timedelta(days=int(talk.split()[0]), hours=1)).isoformat(), "channel": "call",
                         "conversation": True})
        r = call("POST", "/check-contact", json={
            "now": now.isoformat(), "channel": ch, "history": hist, "policy_cap_7d": cap or None,
            "to_workplace": work, "mode": mode,
            "flags": {**flags, "consumer_tz": [] if tz == "Unknown" else [tz], "opted_out": opted}})
        j = r.json()
        if r.status_code != 200:
            st.error(j)
        elif j["allowed"]:
            st.success(f"Allowed ({'legal requirement' if j['basis'] == 'law' else 'policy standard'} checks passed).")
        else:
            st.error("Not allowed:")
            for reason in j["reasons"]:
                st.write("- " + CONTACT_REASON.get(reason, reason))
        if tz == "Unknown":
            st.caption("Time zone unknown: the time must be convenient in every US time zone.")

# --------------------------------------------------------------------------- message check
with tab_msg:
    st.write("Check any outbound draft against the message guardrail before it reaches a reviewer.")
    m_text = st.text_area("Draft", "Acme Lending: your payment of $250.00 is due Dec 5. Reply STOP to opt out.",
                          height=120)
    c1, c2, c3 = st.columns(3)
    m_lender = c1.text_input("Lender name", "Acme Lending", key="m_lender")
    m_channel = c1.selectbox("Channel", ["sms", "email", "call_script"], key="m_channel")
    m_amounts = c2.text_input("Amounts on the account (comma separated)", "250")
    m_hard = c2.checkbox("Hardship case")
    m_mode = c3.radio("Sender", ["first_party", "debt_collector"], key="m_mode",
                      format_func=lambda m: "Lender's own team" if m == "first_party" else "Third-party agency")
    if st.button("Check message", type="primary"):
        try:
            amts = [float(a) for a in m_amounts.replace("$", "").split(",") if a.strip()]
        except ValueError:
            st.error("Amounts must be numbers, e.g. 250, 125.50")
            st.stop()
        j = call("POST", "/check-message", json={"text": m_text, "lender": m_lender, "channel": m_channel,
                                                 "amounts": amts, "hardship": m_hard, "mode": m_mode}).json()
        if j["ok"]:
            st.success("No guardrail findings. A person still approves it before sending.")
        else:
            for f in j["findings"]:
                st.error(f"{RULE.get(f['rule'], f['rule'])} — “{f['detail']}”")

# --------------------------------------------------------------------------- monitoring
with tab_mon:
    st.markdown("**Live check (this session).** The API keeps a running count of the signals it has produced - "
                "never the message text - and compares two shares with the reference period. The check needs at "
                "least 100 messages before it can say anything.")
    if st.button("Refresh monitor"):
        pass
    m = call("GET", "/monitor").json()
    c1, c2, c3 = st.columns(3)
    c1.metric("Messages seen", m["n"])
    for col, (key, label) in zip((c2, c3), (("hardship_share", "Read as hardship"),
                                           ("low_conf_share", "Low confidence (sent to a person)"))):
        chk = m["checks"][key]
        val = "-" if chk["share"] is None else f"{chk['share']:.0%}"
        col.metric(label, val, help=f"Reference {m['reference'][key]:.0%}; expected band at this volume "
                                    f"{chk['band'][0]:.0%}-{chk['band'][1]:.0%}")
        col.caption({"collecting": f"Collecting ({m['n']}/{m['min_batch']})", "ok": "Within the expected band",
                     "alert": "ALERT: outside the expected band"}[chk["status"]])
    st.divider()
    st.markdown("""
**Backtest on real public data (2020-2023).** The same checks run on four years of complaints that the model
never saw, quarter by quarter, against a 2018-2019 reference:
- The standard drift score (PSI) on the hardship mix never left "stable" (max 0.09), but the **hardship-share
  check fired in 11 of the 12 quarters from 2021 Q1**: complaints read as hardship fell from 26% to about 18%.
- The model itself did not degrade: agreement with the larger teacher model stayed at 84-89% every year and the
  low-confidence share stayed near 17%. **The world changed, not the model** - a signal for the strategy team,
  not a retrain.
- Risk model: in the COVID stress period predicted charge-off was 43% vs 60% observed (calibration error 0.17).
  Recalibrating on the first 3 months of matured loans closed the average gap (to 0.2 points) and cut the error
  to 0.10; still above the 0.05 tolerance, so the rule escalates to a model review.
""")
    for name, cap in [("fig_monitor_text.png", "Hardship share by quarter vs expected band"),
                      ("fig_monitor_calibration.png", "Calibration before and after recalibration (stress period)")]:
        if (FIG / name).exists():
            st.image(str(FIG / name), caption=cap)

# --------------------------------------------------------------------------- about
with tab_about:
    st.markdown("""
**What it does.** Reads a borrower's message after a missed payment, works out what is going on (a hardship,
a dispute, a stop-contact request, signs of vulnerability), recommends the most supportive fitting treatment,
drafts the outreach, and checks every contact and message against Reg F-based guardrails. **A person approves
every message.**

**How.** A 14B open-weight LLM labelled 4,000 public CFPB complaints; a RoBERTa model distilled from those
labels runs here on CPU (~0.1 s per message). Rules handle routing and compliance so every decision can be read
line by line.

**Evidence (public data).**
- Hardship reason vs. 12-month charge-off, LendingClub hardship plans, out of time (pre-registered):
  **+1.4 AUC points (95% CI +0.4 to +2.5)**; unchanged with divorce, death in family and disability withheld.
- Routing on 200 held-out complaints: **90%** of cases that need a specialist reach one (pre-registered;
  95% CI 86-94%); **96%** with the safety net added afterwards. Supportive-only rule: 0 violations.
- Message guardrail: on a held-out test set it blocked 14 of 15 non-compliant drafts on first pass and
  0 of 5 compliant ones (one rule was then fixed). The same author wrote rules and tests, so an
  independent test set is still needed before quoting a rate.
- Safety flags are set for recall, so some routine messages are also sent to a person (false alarms).

**Limits.**
- Trained on CFPB complaints, which differ from messages sent to a lender; a pilot on a lender's own
  messages is needed to size the workload benefit.
- The distilled model agrees with reference labels at kappa ~0.5 and misses some rare causes (income timing,
  family events) - which is why low-confidence cases go to a person.
- On complaint-type messages most cases go to a specialist: the value is fast, correct triage, not automation.
- Reg F binds third-party debt collectors; for a lender's in-house team it is applied here as a policy
  standard. Not legal advice.
- The borrower's message is masked for personal data and never stored; the review log is reset when this
  app restarts.
""")
    for name, cap in [("fig_lift.png", "AUC gain from the hardship reason"),
                      ("fig_groups.png", "Observed vs predicted charge-off by reason"),
                      ("fig_cfpb_trend.png", "Complaint mix 2015-2023")]:
        if (FIG / name).exists():
            st.image(str(FIG / name), caption=cap)
