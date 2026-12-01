# Words Before Default: speaker script

Plain-language storyline for the presentation. About 15 minutes plus a 3-minute live demo and questions.
Each section matches one slide and is also stored in that slide's speaker notes. Times are targets.
The backup answers at the end are for questions, not for reading aloud.

---

## 1. Words Before Default (0:30)

Good afternoon. I'm Shubham, and this is Words Before Default.

When a borrower misses a payment, they often tell you why. This project reads that message and helps a
collections team respond in the right way: helpful when the borrower is struggling, careful when they dispute
the debt, and always inside the rules.

Everything you'll see runs on a laptop, cost nothing to build, and uses only public data.

## 2. Same days past due, different right answers (1:00)

Here are three borrowers. All three are fifteen days late. In the payment data they look identical.

The first lost their job and can pay half. The right move is a hardship plan and fewer calls.

The second says the loan is already paid and asks us to stop calling their sister. The right move is to pause,
check the account, and never contact a third party.

The third is waiting for a paycheck on Friday. A simple reminder, or moving the due date, solves it.

The payment record cannot tell these apart. The message can. That's the gap this project fills.

## 3. What we built (1:00)

Here is the whole system on one slide.

A message comes in. First we remove personal details like names, phone numbers and account numbers. Then a
small language model reads it and pulls out the signals: is this a hardship, a dispute, a request to stop
contact? Can they pay? Do they want to?

A rule table turns those signals into a recommendation. We chose rules on purpose: every decision can be read
line by line and explained to a regulator.

Then we draft a message, check it and the contact plan against Regulation F-style guardrails, and a person
approves it. Nothing is sent automatically. Every decision goes into a tamper-evident log. And the whole
thing is monitored over time.

Now let me show you the evidence, step by step.

## 4. Step 3: Does text carry credit signal? (1:00)

The first question: is there anything in borrower text at all? A 2019 paper called "When Words Sweat" found
that the words in loan applications predict default beyond financial data. We repeated that test on about
110,000 LendingClub loans, training on older years and testing on later ones.

The answer is yes, but the effect is small: about two-thirds of an AUC point on top of a strong financial
model, and the confidence interval stays above zero.

The surprise is the bar on the right. FinBERT sentiment, a popular finance model that scores tone, adds
nothing. Sounding negative is not the same as being risky. So instead of measuring mood, we decided to extract
the structure of the hardship: what happened, whether it's temporary, and what the borrower is asking for.

One more lesson: words like "retired" or "college" act as stand-ins for age and education. That's why text in
this project is used only to choose how to help in collections, never to approve or price a loan.

## 5. Step 4: Teaching a small model to read hardship (1:15)

To extract that structure, we needed labelled examples. We started with Gemini's free tier, but it ran out
of quota after about fifteen requests. So we ran an open-weight model, Qwen 14B, on free Colab and Kaggle GPUs.
It labelled almost 4,000 public CFPB complaints from installment and payday borrowers.

How do we know the labels are any good? We built a separate set of 200 complaints that no model trained on.
Those reference labels were checked against a team member's own independent labels, with strong agreement on
hardship type.

A 14-billion-parameter model takes about 25 seconds per message on a GPU. That's too slow and too expensive
for a collections floor. So we trained a much smaller model, RoBERTa, to imitate it. The chart shows they
agree with the reference about equally well on most fields. The small one runs in about a tenth of a second
on a laptop.

Where it's weaker, intent and requested remedy, we don't let it act alone. Low-confidence cases go to a person.

## 6. Step 5: Does the hardship reason predict charge-off? (1:15)

Next question: if we know why someone is struggling, do we know more about whether they'll recover?

LendingClub is the only public source that records a borrower's hardship reason and what happened to the loan
afterwards. We used about 7,700 borrowers who were already late when they entered a hardship plan. Before
running anything, we wrote down the design: which years to train on, which to test on, and which result
would count as the headline. That's called pre-registration, and it stops us from picking the best-looking
number after the fact.

Result: adding the stated reason improves the model by 1.4 AUC points on loans it had never seen, and the
confidence interval stays above zero for both model types.

To be clear about size: the overall AUC is about 0.59, because public data has no payment history. The
reason is a modest add-on, not a new scorecard. The real value is in what we do with the signal, which is the
next part.

## 7. Fairness: sensitive reasons stay out of any score (1:00)

Some hardship reasons are sensitive. Divorce can reveal marital status, which fair-lending law protects, and
the fair-lending rules cover collections, not just approvals. Disability is health information.

So we took those three reasons out and re-ran the test. The gain stayed the same: 1.4 points. It comes from
job loss, which really is riskier, and from "too many bills", which is less risky than the model expected.

For the sensitive reasons the signal was weak, the groups were small, and for two of the three it pushed
predictions the wrong way. Our rule: a sensitive reason can send a borrower to more supportive care, but it
never goes into a risk score.

## 8. Step 6: Triage that puts the right cases in front of a person (1:15)

Now the part a collections team would use day to day: does the system route each case correctly?

We tested it on the 200 held-out complaints. Before running the test, we set the bar: at least 90% of cases
that need a specialist, like disputes, fraud claims or vulnerable borrowers, must reach one. It reached 90%.
After we studied the misses, we added a safety net that brought it to 96%. That second number is optimistic,
because we used the test set to decide what to fix, and we label it that way.

The most important number is the zero. We built in a rule that a borrower's words can only reduce contact
pressure, never increase it. We tested that rule on more than 66,000 combinations, and it never broke.

The honest cost: on complaint-type messages, almost every case goes to a person. So the value here is fast,
correct triage, not replacing people.

## 9. Guardrails on every contact and every message (1:00)

Two checks run before anything reaches a borrower.

The contact check asks: may we call this person right now? It knows quiet hours, the seven-calls-in-seven-days
limit, and the waiting period after a conversation. It also covers stop-contact requests, attorneys, workplace
restrictions, open disputes and bankruptcy.

The message check reads the draft. It looks for threats, mentions of the debt to third parties, wrong amounts,
pressure on someone in hardship, and sensitive details repeated back to the borrower.

On a held-out set of test drafts it blocked 14 of 15 bad ones and none of the good ones. I wrote both the rules
and those tests, so the next step is an independent test set before we quote a rate.

One legal note: Regulation F applies by law to third-party debt collectors. For a lender's own in-house team,
we apply it as a policy standard. This is not legal advice.

## 10. Live demo (3:00)

Let me show you the working system. It runs offline on this laptop. Every message in it is made up.

[Demo order: 1. The job-loss example: hardship specialist, payments paused 30 days, two calls a week at most.
2. "Says it's paid; too many calls": compliance review, no calls, no third-party contact, no payment request.
3. Approve a draft as a named reviewer and point at the audit log. 4. Contact check: set seven calls this week
and show the eighth is blocked, with the rule cited. 5. Message check: paste a threatening draft and show it
is stopped. 6. The Monitoring tab.]

If the live demo fails, the same walkthrough is in the recorded video.

## 11. Step 8: Monitoring caught a real shift (1:15)

A model is only as good as the world it was built for. So we asked: would we notice if that world changed?

We replayed four years of complaints, 2020 to 2023, through the system, quarter by quarter, and compared each
quarter with 2018 and 2019.

The usual drift score in credit, PSI, said everything was stable. It never crossed its warning line. But our
simpler check, "is the hardship share outside its normal range?", fired in 11 of the 12 quarters from 2021
onwards. Complaints describing a hardship fell from about 26% to about 18%, while disputes rose.

Then we checked whether the model itself had got worse. It hadn't: agreement with the large model stayed between
84 and 89% every year. So the message for a risk team is: the borrowers changed, not the model. That calls for
a strategy conversation, not a retrain.

## 12. When outcomes drift: recalibrate, then escalate (1:00)

The risk model needs a different kind of watching, because loan outcomes arrive a year later.

We took the model trained on 2017 and 2018 and ran it on plans that started just before COVID. It expected 43%
of those borrowers to go bad; 60% did. Our rule says: if the predicted rate is off by more than five points,
recalibrate.

We recalibrated using only the first three months of those loans, as if their outcomes had just come in, and
checked it on the later months. The average gap closed almost completely, and the calibration error fell from
0.17 to 0.10.

But 0.10 is still above our tolerance of 0.05, so the rule escalates to a full model review. That's the right
call. A shock like COVID needs more than a quick adjustment.

## 13. What this does not show yet (1:00)

I want to be clear about the limits.

Complaints to a regulator are not the same as messages to a lender. Public data has no payment history. Our
reference labels come from one AI labeller, checked by one person. I wrote both the guardrail rules and the
tests for them. And because the safety flags favour catching every real case, some routine messages also go to
a person.

None of these is hidden. Each one is written up in the project, with the numbers.

## 14. What a lender's own data would add (1:00)

Everything so far proves the method on public data. The next step is a pilot on a lender's own data, and it
can start safely.

Month one: shadow mode. The system reads incoming messages and makes suggestions, but no one acts on them. We
measure how often it agrees with experienced agents and what the real message mix looks like.

Month two: assisted mode for one team, with a person approving every message.

Month three: compare against a control group on cure rates, complaints and contact compliance.

A lender's data also adds what public data can't: payment history, the borrower's own words instead of a
reason code, and the outcomes of each treatment. That last one is what would let us move from a rule table to
a recommender that learns.

## 15. Close (0:30)

To sum up. The words borrowers write before default carry real signal. A small, cheap model can read them. And
with guardrails, human approval and monitoring, that signal can make collections both more effective and more
humane.

Thank you. I'm happy to take questions.

---

## Backup answers (for questions)

**"So a lender would see 1.4 AUC points?"**
We don't know, and it could go either way. A lender's base model has payment history, so the reason may add
less. A lender's own text, the borrower's own words rather than a nine-code menu, carries more, so it may add
more. Only the lender's data answers that, which is what the pilot measures.

**"Why 2017-2020 data?"**
To judge a 12-month outcome we need loans with a year of follow-up. LendingClub's hardship fields start in
2017, and its last public file is the December 2020 snapshot; it closed its retail notes platform at the end
of 2020 and became a bank in 2021. No newer public file exists. We checked that the language is still current
with complaints through 2023.

**"Why rules and not a learned recommender?"**
No public data says which treatment worked for whom. A learned model would only copy our labels. Rules are
transparent and testable. With a lender's treatment outcomes, a learned recommender becomes possible, still
inside the same guardrails.

**"Does Regulation F apply to a lender collecting its own loans?"**
Generally not by law: it binds third-party debt collectors, and a creditor collecting in its own name is
excluded. A creditor using a different name becomes a debt collector. We apply it as a policy standard
because unfair-practice rules and state laws still apply. Not legal advice.

**"What about personal data and LLMs?"**
Text is masked before any model sees it and is never stored. The optional LLM rewrite only sees our template,
never the borrower's message. The production design runs the model in-house, as we did.

**"Why is almost everything sent to a person?"**
On complaint-type text most cases do need a person, and the safety flags are set to catch every real dispute
or stop request, so some routine messages are flagged too. A lender's inbound mix is likely more routine; the
pilot measures the real workload.

**"How long would a pilot take, and what does it need?"**
About three months: read-only access to masked inbound messages, account status and contact history, one
collections team for month two, and a control group for month three.
