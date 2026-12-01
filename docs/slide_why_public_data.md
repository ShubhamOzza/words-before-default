# Slide: Why public 2017-2020 data, and what a lender's own data adds

Audience: course panel and lending-industry reviewers. Placement: right after the roll-rate results slide.
Figures: `reports/figures/fig_cfpb_trend.png` (right half); `reports/figures/fig_lift.png` goes on the results slide before it.

---

## On the slide

**Headline:** The method is proven on the newest public data. A lender's own recent data is what sizes the gain.

**Left column: why these years**

- **Outcomes need history.** To judge a 12-month roll rate, every loan needs 12 months of follow-up after its hardship plan started.
- **The newest public file stops in 2020.** LendingClub is the only public source with individual loans, the borrower's stated hardship reason, and what happened next. Its hardship fields start in 2017. Its last public file covers loans through 2020 Q3. It closed its retail investor platform on 31 Dec 2020 and became a bank in Feb 2021. No newer public file exists.
- **So:** plans from Jan 2017 to Mar 2019 have a clean 12-month window (10,902 loans). Plans from Apr 2019 to Feb 2020 ran into COVID (2,744 loans). We used them as a stress test, not as the main result.
- **Result:** the stated reason adds +1.4 AUC points (95% CI +0.4 to +2.5) out of time. The gain is the same with divorce, death in family and disability withheld.

**Right column: is the language still current?** (figure `fig_cfpb_trend.png`)

- 28,728 CFPB complaints about installment, payday and personal-line loans, 2015-2023, labelled by our distilled model. Industry-wide; no single lender analysed.
- Since 2021, fewer complaints describe a hardship (26% → 18-20%) and more contest the debt (45% → 57%). CFPB's own "struggling to pay" tag falls the same way, with no model involved.
- **Implication:** the 2021+ mix is different. Telling a hardship apart from a dispute matters more now, and any model trained on old text must be recalibrated on recent data.

**Footer: what a lender's own data adds**

| Public proof (this project) | With a lender's recent portfolio |
|---|---|
| Hardship reason = an agent's code | Reason from the borrower's own words: emails, chat, call notes |
| No payment history in the base model | Full payment and contact history in the base |
| Outcomes end Dec 2020 | Recent vintages, including post-2021 behaviour |
| AUC gain measured on LendingClub borrowers | AUC gain measured on that lender's borrowers; this sizes the value |

---

## Speaker notes (about 60 seconds)

"A fair question is why we used 2017-2020 data when collections teams work on today's portfolios. To test whether text predicts roll rates, we need loans whose outcome is already known: 12 months after the hardship plan started. The only public loans with a hardship reason and an outcome are LendingClub's. Those fields start in 2017, and the last public file ends in 2020. Nothing newer is public. So 2017 to early 2019 is the newest clean window, and we fixed the train/test split in writing before running the model.

On that data, knowing why the borrower is in hardship adds about 1.4 AUC points, out of time. That is small but real. It does not depend on sensitive reasons such as divorce or disability, so we leave those out of any score.

Is the 2017 language still relevant? We checked complaints through 2023. The mix has shifted: more borrowers now contest the debt, and fewer describe a hardship. CFPB's own tags show the same shift. A collections model has to separate the two, and it has to be retrained on recent data.

The pipeline runs end to end. Pointed at any lender's recent accounts and borrower messages, it measures the gain on that lender's own book."

---

## Backup Q&A (not on the slide)

**"So the lift on a lender's book will be 1.4 points?"**
No. We don't know, and it could go either way. A lender's base model already has payment history, so the reason may add less on top of it. A lender's own text (the borrower's own words, not a 9-code menu) carries more information, so it may add more. Only that lender's data answers this.

**"Why not use COVID-era plans?"**
2020 was a policy shock: forbearance, stimulus checks, and payment holidays changed default behaviour. We report plans whose follow-up ran into 2020 separately as a stress test. The logistic model kept a positive gain (+0.9 AUC points, CI +0.1 to +1.6). The gradient-boosted model's base version broke down (AUC 0.53), which is one reason we prefer the simpler model.

**"Why stop at 2023 for complaints?"**
As of Nov 2026, the CFPB's public download and API no longer include complaint narratives. We used a public mirror that runs to Feb 2024. 2024 has only 97 narratives, so it is left out.

**Limits we state up front**
- Complaints are a self-selected group of borrowers, not the borrower population.
- The distilled model agrees with the reference labels at kappa about 0.5, so we read changes over time, not levels. It misses some rare hardship causes (family event, income timing, unexpected expense), so we don't report trends for those.
- The roll-rate base model is weak (AUC about 0.59) because public data has no payment history.
