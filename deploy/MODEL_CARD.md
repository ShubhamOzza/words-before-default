---
language: en
tags:
  - text-classification
  - finance
  - collections
  - responsible-ai
pipeline_tag: text-classification
---

# Words Before Default: hardship-aware collections triage

Research prototype for near-prime installment lending, built on public data for a graduate NLP course
project. It reads a borrower's message after a missed payment, identifies what is going on, recommends the
most supportive fitting treatment, drafts the outreach, and checks every contact attempt and message against
guardrails based on Regulation F. **A person approves every message.**

**Links:** [code and full write-up on GitHub](https://github.com/ShubhamOzza/words-before-default) ·
[project page](https://shubhamozza.github.io/words-before-default/) · slides and speaker script in `presentation/`.

## What is in this repository

| Path | What it is |
|---|---|
| `models/students/private/students/roberta-base/` | RoBERTa-base multi-task model: hardship type, ability to pay, intent, requested remedy, distress |
| `models/distilled/hardship_student.joblib` | Brand-blind TF-IDF / bge-small classifiers for five collector-conduct (Reg F) concerns |
| `models/treatment/vulnerability.joblib` | Vulnerability classifier (used together with keyword rules) |
| `src/wbd/` | Pipeline code: PII masking, signal extraction, treatment policy, guardrails, review log |
| `app/` | FastAPI service and Streamlit reviewer console |
| `run_demo.bat`, `deploy/run_local.ps1` | One-click local demo (Windows, works offline) |
| `Dockerfile`, `start.sh` | Container that runs the API and the console |
| `demo/words_before_default_demo.mp4` | Captioned 2-minute walkthrough |
| `presentation/` | Slides (PowerPoint and PDF) and the speaker script |

## Intended use

Decision support for collections staff: triage incoming borrower messages, route disputes, fraud claims,
stop-contact requests and vulnerable borrowers to the right team, and propose supportive options.

**Out of scope:** credit approval, pricing or limit decisions; any automated sending without human approval;
any use of the hardship reason to increase collection pressure. The policy enforces a supportive-only rule:
a borrower's message can lower contact pressure, never raise it.

## Training data

- 4,000 public CFPB complaint narratives (installment, payday, personal line of credit, earned-wage products,
  payday-debt collection), personal data masked before labelling. Labels from an open-weight 14B LLM
  (Qwen2.5-14B-Instruct); 200 held-out complaints with reference labels validated against a human annotator.
- LendingClub hardship-plan loans (2017-2020) for the roll-rate analysis.
- TF-IDF vocabularies are **brand-blind**: words used almost only in one company's complaints are removed.

## Evaluation (held-out data, 95% bootstrap CIs)

- Hardship reason vs. 12-month charge-off on LendingClub hardship plans, out of time, pre-registered design:
  +1.4 AUC points (+0.4 to +2.5); unchanged with divorce, death in family and disability withheld.
- Distilled model vs. reference labels: hardship group kappa ~0.50 (teacher LLM 0.48); about 0.1 s per
  message on CPU.
- Routing (200 held-out complaints, pre-registered): 90% of cases that need a specialist reach one
  (86-94%); 96% with a recall-oriented safety net added afterwards (post hoc, optimistic).
- Supportive-only rule: 0 violations on held-out data and on every combination of model outputs tested.

## Monitoring

Fixed thresholds: PSI 0.10 watch / 0.25 act; key shares (hardship, low confidence) outside a 3-sigma band;
ECE above 0.05 or mean gap above 5 points means recalibrate; still out of tolerance after recalibration, or AUC
down more than 0.03, means model review. The API's `/monitor` endpoint checks live shares from signals only.

- Backtest 2020-2023 (complaints): the hardship-share check fired in 11 of 12 quarters from 2021 while PSI on
  the mix stayed below 0.10. Student-teacher agreement held at 84-89% every year, so the mix changed, not the model.
- Backtest COVID stress period (roll-rate): predicted 43% bad vs 60% observed (ECE 0.17), so recalibrate.
  Recalibration on 3 months of matured loans reduced ECE to 0.10. That is still above tolerance, so the rule
  escalates to a model review.

## Limitations

- Trained on complaints, which differ from messages sent to a lender; a pilot on a lender's own messages is
  needed before any claim about workload.
- On complaint-type text most cases go to a person; recall-oriented flags also send some routine messages to
  a person.
- Misses some rare causes (income timing, family events, unexpected expenses).
- Regulation F binds third-party debt collectors; for a lender's in-house team it is applied here as a policy
  standard. Not legal advice.

## Run it

Windows: double-click `run_demo.bat` (needs the project's Python environment). Any OS with Docker:
`docker build -t wbd . && docker run -p 7860:7860 wbd`, then open http://localhost:7860.
