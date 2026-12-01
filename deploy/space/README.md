---
title: Words Before Default
sdk: docker
app_port: 7860
pinned: false
short_description: Hardship-aware collections triage - research prototype
---

# Words Before Default

Hardship-aware collections triage for near-prime installment lending. A research prototype built on
public data for a graduate NLP course project.

**What it does.** Reads a borrower's message after a missed payment, identifies what is going on (a
hardship, a dispute, a stop-contact request, signs of vulnerability), recommends the most supportive
fitting treatment, drafts the outreach, and checks every contact attempt and message against guardrails
based on Regulation F. A person approves every message.

**Inside.**
- A RoBERTa model distilled from labels produced by an open-weight 14B LLM on 4,000 public CFPB complaint
  narratives (personal data masked before labelling). Runs on CPU in about 0.1 s per message.
- Brand-blind TF-IDF classifiers for collector-conduct concerns; a vulnerability detector (keyword rules
  plus a classifier).
- A transparent rule-based treatment policy with a supportive-only invariant: a borrower's message can
  lower contact pressure, never raise it.
- Contact and message guardrails; an append-only, hash-chained review log.
- FastAPI service (internal) and a Streamlit reviewer console.

**Evidence and limits** are summarised in the app's "How it works and limits" tab. In short: the
recommendations are decision support, trained on complaints rather than on messages to a lender, and
most complaint-type cases are routed to a person. Not legal advice.

**Data.** Public CFPB complaint narratives and public LendingClub loan data only. The examples in the app
are synthetic. Do not enter real borrower information.
