# Words Before Default

**Hardship-aware collections triage for near-prime installment lending.**
Graduate NLP course project (LLMs in Finance). Shubham Oza and Harsh Joshi.

After a missed payment, a borrower often explains what happened: a lost job, a medical bill, a pay date that
moved, a charge they dispute, a request to stop calling. Payment data cannot tell these cases apart; the words
can. This project reads that message, works out what is going on, recommends the most supportive next step
that fits, drafts the outreach, and checks every contact attempt and every message against guardrails based on
Regulation F. **A person approves every message.**

**Project page:** https://shubhamozza.github.io/words-before-default/ ·
**Models, app and demo video:** https://huggingface.co/ShubhamOza/words-before-default-models ·
**Slides and speaker script:** [`docs/presentation/`](docs/presentation/)

Everything was built on free tools and public data (LendingClub loan files, CFPB complaint narratives).
The public results are **proof of method**, not an estimate of what a given lender would see: that needs a
pilot on the lender's own messages and payment history.

---

## Results at a glance

| Question | Answer (held-out data, 95% bootstrap CI) | Where |
|---|---|---|
| Does borrower text carry credit signal beyond financials? (paper replication) | Yes, small: **+0.7 AUC points** (+0.5 to +0.9) on 52k out-of-time LendingClub loans | Step 3 |
| Can a cheap model read hardship from text like a 14B LLM does? | RoBERTa student matches the 14B teacher on hardship group (kappa 0.50 vs 0.48), ~0.1 s per message on a laptop CPU | Step 4 |
| Does the stated hardship reason predict 12-month charge-off? | **+1.4 AUC points** (+0.4 to +2.5), pre-registered, out of time; unchanged with divorce, death in family and disability withheld | Step 5 |
| Does the triage send the cases that need a person to one? | **90%** (86 to 94%) pre-registered; 96% (93 to 99%) with a safety net added afterwards | Step 6 |
| Can text ever make collection harsher? | No: **0 violations** of the supportive-only rule on 200 held-out cases, 46,656 grid cases and 20,000 random cases | Step 6 |
| Would we notice when the world changes? | Backtest 2020-2023: the hardship-share alarm fired in **11 of 12 quarters** from 2021; the standard drift score (PSI) never did | Step 8 |

Absolute AUCs are low (about 0.59 for the roll-rate model) because public LendingClub files carry no payment
history or servicing notes. The reason adds a modest, real signal; the business case rests on **correct, fast,
compliant triage**, not on a large risk-score lift.

---

## How it works

```mermaid
flowchart LR
    M[Borrower message] --> P[PII masking]
    P --> S[RoBERTa student<br/>hardship, ability, intent,<br/>remedy, distress]
    P --> R[Reg F concern classifier<br/>brand-blind TF-IDF]
    P --> V[Vulnerability rules + classifier]
    P --> K[Safety keywords<br/>dispute, stop contact, third party]
    S & R & V & K --> POL[Rule-based policy<br/>supportive-only invariant]
    POL --> D[Draft from template<br/>optional LLM rewrite]
    D --> G[Message guardrail]
    POL --> C[Contact guardrail<br/>7-in-7, quiet hours, cease, attorney]
    G --> H[Human reviewer<br/>approve / edit / reject / escalate]
    H --> L[Hash-chained audit log]
    POL -.-> MON[Monitoring<br/>drift, calibration, audits]
```

---

## The steps, in order

Each step says what was done, why, and what came out, including what did not work.

### Step 1: Environment ($0)
Python 3.11 venv on a Windows laptop with no NVIDIA GPU. GPU work ran on free Google Colab and Kaggle
notebooks. Private Hugging Face repos hold derived data and models. Raw LendingClub data is never redistributed.

### Step 2: Data and PII masking
- **LendingClub** (Kaggle): 2,260,668 loans 2007-2018; borrower text (`desc`) exists almost only 2007-2014.
  Modelling sample: 113,671 resolved loans with text (15.5% default).
- **CFPB complaints**: the official API and bulk file no longer carry narratives, so a public Hugging Face
  mirror (2015 to early 2024) was used. Filtered to installment, payday, personal line of credit, earned-wage
  and payday-debt-collection complaints: **29,728 narratives**.
- **PII masking** (`src/wbd/data/pii.py`, 28 tests): emails, phones, SSNs, cards, account numbers, addresses,
  cued names, ZIPs. Keeps amounts and dates. Known gap: a bare name with no cue word.

### Step 3: Paper replication, "When Words Sweat" (Netzer, Lemaire & Herzenstein, 2019)
The paper showed that loan-application text predicts default beyond financials (on Prosper data). We ran a
conceptual replication on LendingClub: train 2007-2012 (57,972 loans), test 2013-2014 (52,346).

| Model (test AUC) | Financial only | + text | Lift (95% CI) |
|---|---|---|---|
| Logistic regression + TF-IDF | 0.6888 | 0.6904 | +0.0016 (-0.0017, +0.0049), not significant |
| Gradient boosting + TF-IDF | 0.6897 | 0.6959 | **+0.0062 (+0.0036, +0.0089)** |
| Gradient boosting + BGE embeddings | 0.6897 | 0.6965 | **+0.0067 (+0.0047, +0.0090)** |
| Gradient boosting + FinBERT embeddings | 0.6897 | 0.6930 | +0.0032 (+0.0011, +0.0055) |
| FinBERT sentiment only | | | +0.0002, no signal |

Lesson: text adds a small, real signal. **Sentiment is not credit risk** (FinBERT tone had no signal), so the
next step extracts the *structure* of hardship instead. Words such as "retired" and "college" act as age and
education proxies, which is why text here is used **only for collections treatment, never for approval or
pricing**.

### Step 4: Hardship extractor (LLM labels, validated, distilled)
- **Schema** (`src/wbd/features/hardship_schema.py`): hardship type (12 values), duration, ability to pay,
  intent to pay, requested remedy, vulnerability, Reg F conduct concerns, distress, evidence quote.
- **Teacher**: Gemini's free tier ran out after about 15 requests, so we switched to open-weight models on free
  GPUs. Qwen2.5-14B-Instruct (prompt v3) beat the 7B on every main field and labelled **3,999 of 4,000**
  complaints (Colab plus two Kaggle shards, checked for consistency).
- **Reference set**: 200 held-out complaints labelled by Claude, validated against a team member's independent
  labels on 45 complaints (hardship type kappa 0.69). The annotator occasionally used an AI assistant to clarify
  complaint wording; final labels were their own. We call these *reference labels*, never human gold.
- **Teacher vs reference**: hardship kappa 0.48, intent 0.61, ability 0.56, Reg F F1 0.70.
- **Student (deployed)**: RoBERTa-base multi-task model fine-tuned on teacher labels; field choices made on a
  validation split, never on the reference set.

| Field (kappa vs reference) | 14B teacher | TF-IDF student | RoBERTa student |
|---|---|---|---|
| Hardship group | 0.48 | 0.47 | **0.50** |
| Hardship type | 0.48 | 0.41 | 0.49 |
| Ability to pay | 0.56 | 0.44 | 0.45 |
| Intent to pay | 0.61 | 0.45 | 0.54 |
| Distress | 0.52 | 0.38 | 0.47 |
| Requested remedy | 0.53 | 0.47 | 0.36 (weakest field) |

Speed: about 0.12 s per message on a laptop CPU vs about 25 s on a T4 GPU for the 14B teacher (about 200x).
Blind spots: income timing, family events and unexpected expenses are rare in complaints and the student
rarely predicts them, so low-confidence cases go to a person.

### Step 5: Roll-rate model (does the reason predict charge-off?)
- **Data**: LendingClub hardship-plan loans, plans January 2017 to February 2020. LendingClub is the only
  public source with a hardship reason *and* a later outcome; its last public loan file is the December 2020
  snapshot (it closed its retail notes platform that month and became a bank in 2021).
- **Outcome**: fixed 12-month window (31+ days late within 12 months and never cured), validated at 97.3%
  agreement against an earlier snapshot.
- **Pre-registered design** (committed before any run): train January 2017 to June 2018; TEST July 2018 to
  March 2019; STRESS April 2019 to February 2020 (window runs into COVID, never the headline). Population:
  already past due at plan start. LR and LightGBM, Optuna (40 trials) with month-grouped CV, Platt/isotonic
  calibration, paired bootstrap on the AUC difference.

| Test set (3,342 loans, 56% bad) | Without reason | With reason | Lift (95% CI) |
|---|---|---|---|
| Logistic regression | 0.581 | 0.595 | **+0.014 (+0.004, +0.025)** |
| LightGBM | 0.577 | 0.591 | **+0.014 (+0.002, +0.027)** |

- **Fairness**: divorce and death in family (can reveal marital status, a protected basis under ECOA / Reg B)
  and disability (health) were withheld: **lift unchanged (+0.014)**. For those reasons the signal was weak, on
  small groups (229 test loans), and for divorce and disability it moved predictions the wrong way. Rule adopted: sensitive reasons may route a borrower to supportive treatment, never into a score.
- **Stress period**: LR held up (+0.009); LightGBM's base model collapsed under the shift (AUC 0.53). LR is
  preferred for robustness.
- **An earlier version (v1) was archived**, not hidden: immature outcomes and a design chosen after seeing
  results. Its lift was not significant.

### Step 5b: Is the text side still current?
The RoBERTa student scored all 28,825 complaints 2015 to early 2024. Complaints read as hardship fell from about
26% (2015-2020) to 18-20% (2021-2023), while contests rose from 45% to 55-57%. The drop was confirmed in three
independent ways: CFPB's own "struggling to pay" tag (12% to 7-9%, no model involved), the 14B teacher, and a
stable student-teacher gap every year (no model drift). We do not claim why.

### Step 6: Treatment recommender, guardrails, human in the loop
- **Policy** (`src/wbd/treatment/policy.py`): a readable rule table, because no public data links treatments to
  outcomes; a learned recommender would only imitate labels. Call caps: 3 per week by default, 2 for hardship,
  1 for vulnerability care, 0 after a stop request.
- **Supportive-only invariant**: a message can lower contact pressure, never raise it. Enforced in code, with
  every clamp logged.
- **Contact guardrail**: quiet hours 8am to 9pm local time (all US zones if unknown), 7 calls in 7 days, 7 days
  after a conversation, cease, attorney, workplace, opt-out, open dispute or fraud, bankruptcy stay. 18 tests.
- **Message guardrail**: criminal or legal threats, third-party disclosure, identity, wrong amounts, missing
  opt-out, sensitive facts echoed back, pressure in hardship cases, credit threats, abuse.
- **Drafts**: templates by default. An optional LLM rewrite sees only the template, never the borrower's text,
  and any guardrail finding falls back to the template. When a person must check first, the draft is a neutral
  acknowledgment with no payment request.
- **Review log**: named reviewer required, append-only, SHA-256 hash chain, sent text re-checked.

| Routing on 200 held-out complaints | Result |
|---|---|
| Cases needing a specialist that reach one, **pre-registered** | **90.3%** (85.8 to 94.3) |
| Same, with the post-hoc safety net (optimistic: the reference set informed what to fix) | 96% (93 to 99) |
| Disputes flagged / stop-contact requests flagged (post hoc) | 89% / 89% |
| Supportive-only violations | 0 |
| Message red-team, held out | 14 of 15 bad drafts blocked, 0 of 5 good drafts blocked |
| Cost of recall-first flags | 94.5% of complaint-type cases go to a specialist (reference 88%) |

On complaint-type text the value is **fast, correct triage** (pause disputes, honour stop requests, flag
vulnerability), not automation. The same author wrote the guardrail rules and the red-team set, so an
independent test set is still needed before quoting a block rate.

### Step 7: Deployment
- FastAPI service (`app/api.py`) and Streamlit reviewer console (`app/ui.py`); text is masked and never stored.
- **One-click offline demo**: `run_demo.bat` starts both and opens `http://localhost:8765`.
- Docker image (`deploy/space/`) for any machine with Docker.
- Captioned walkthrough video (`deploy/record_demo.py`).
- Private Hugging Face release with a model card (`deploy/MODEL_CARD.md`). Hugging Face now charges for hosted
  Docker apps, so the free route is the local demo plus video.
- **Brand-blind models**: words used almost only in one company's complaints (146 words) were removed from the
  TF-IDF vocabularies. Routing results did not change.
- Every publish is scanned for brand names and personal details first.

### Step 8: Monitoring (`src/wbd/monitoring/monitor.py`)
Thresholds were fixed in advance (industry conventions, not tuned): PSI 0.10 watch / 0.25 act; key shares
outside a 3-sigma band; ECE above 0.05 or mean gap above 5 points means recalibrate; still out of tolerance after
recalibration, or AUC down more than 0.03, means model review.

| Backtest | What happened |
|---|---|
| Text: 2018-2019 reference, 16 quarters 2020-2023 | Hardship share fell from 26% to about 18%. The **share check fired in 11 of 12 quarters from 2021 Q1**; PSI on the mix peaked at 0.09 and never fired. Student-teacher agreement stayed at 84-89% and the low-confidence share near 17%: **the mix changed, the model did not degrade**. |
| Risk: trained Jan 2017 to Jun 2018 | TEST: score PSI 0.01, ECE 0.04, no alert. STRESS: score PSI 1.07 (act), predicted 43% bad vs 60% observed (ECE 0.17), so recalibrate. |
| Recalibration on 3 months of matured stress loans | ECE 0.17 to 0.10 (improvement CI -0.10 to -0.04), mean gap -17 points to +0.2. Still above 0.05, so the rule **escalates to model review**: a COVID-type shock needs more than recalibration. |

Evidently HTML drift reports: `reports/monitoring/`. The API exposes `/monitor`, which compares live shares
with the reference band from signals only (no text). It needs at least 100 messages before it judges.

---

## Responsible-AI choices

- **Collections only.** Text never feeds approval, pricing or limits (ECOA / Reg B covers collections too).
- **Supportive-only**: hardship can only lead to more help, never more pressure; tested exhaustively.
- **Sensitive reasons** (divorce, bereavement, disability, health) route to care and are never echoed in
  messages or used in a score.
- **Regulation F scope**: it binds third-party debt collectors. A creditor collecting its own debts in its own
  name is generally outside it, so for an in-house team it is applied here as a **policy standard**. Not legal
  advice.
- **Privacy**: PII masked before any model; borrower text never stored; LLM rewrite never sees it.
- **Human approval** of every message, with a tamper-evident log.
- **Honest evaluation**: pre-registered designs, held-out sets, CIs on every headline number, post-hoc results
  labelled as such, superseded versions archived rather than deleted.

## Limitations

- CFPB complaints are not messages sent to a lender; a pilot on a lender's own inbound messages is needed before
  any workload or loss claim.
- Public LendingClub data has no payment history; real lift could be smaller (richer base model) or larger
  (richer text).
- The student is weaker than the teacher on intent and distress and weakest on requested remedy (kappa 0.36),
  so remedy only ever leads to a supportive option or human review.
- Reference labels come from one AI labeller validated on 45 complaints by one person.
- Red-team sets were written by the same author as the rules.
- Recall-first safety flags send some routine messages to a person.

---

## Run it

**Windows, one click** (after setup): double-click `run_demo.bat`. Works offline. Port 8765.

**Setup**
```powershell
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pip install -r requirements-nlp.txt --extra-index-url https://download.pytorch.org/whl/cpu
```
The trained models are in the Hugging Face release (`models/`); copy them into `models/` before running.

**Docker**: `python deploy/build_space.py` stages the image context in `deploy/_staging`, then
`docker build -t wbd deploy/_staging` and `docker run -p 7860:7860 wbd`.

**Reproduce the numbers**
```powershell
$env:PYTHONPATH="src"
.venv\Scripts\python -m wbd.models.replication            # Step 3
.venv\Scripts\python -m wbd.models.rollrate                # Step 5 (headline)
.venv\Scripts\python -m wbd.analysis.rollrate_fairness     # Step 5 fairness
.venv\Scripts\python -m wbd.analysis.cfpb_trends analyse   # Step 5b
.venv\Scripts\python -m wbd.treatment.evaluate             # Step 6
.venv\Scripts\python -m wbd.monitoring.monitor             # Step 8
.venv\Scripts\python -m pytest -q                          # 95 tests
```

## Repository layout

| Path | Contents |
|---|---|
| `src/wbd/data/` | Download, cleaning, PII masking, hardship outcomes |
| `src/wbd/features/` | Hardship label schema |
| `src/wbd/labeling/` | LLM labelling, agreement scoring, shard merge |
| `src/wbd/models/` | Replication, distillation, fine-tuning, roll-rate, brand-blinding |
| `src/wbd/analysis/` | Fairness, complaint trends, figures |
| `src/wbd/treatment/` | Signals, policy, vulnerability, drafts, review log, evaluation |
| `src/wbd/guardrail/` | Contact and message guardrails |
| `src/wbd/monitoring/` | Drift, calibration and audit checks |
| `app/` | FastAPI service and Streamlit console |
| `deploy/` | Docker package, release builder, model card, demo launcher and recorder |
| `notebooks/` | Replication write-up, Colab/Kaggle labelling and fine-tuning notebooks |
| `reports/` | Result JSON/CSV files and figures |
| `docs/` | Presentation, speaker script, slide notes |
| `tests/` | 95 unit and integration tests |

## Data sources

- LendingClub loan data via Kaggle (`wordsforthewise/lending-club`) and the December 2020 public snapshot.
  Not redistributed here.
- CFPB Consumer Complaint Database narratives via the public Hugging Face mirror
  `BEE-spoke-data/consumer-finance-complaints`.
- All borrower messages in the app and video are synthetic.
