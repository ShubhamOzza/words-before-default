import sys
import nbformat as nbf

out = sys.argv[1]
nb = nbf.v4.new_notebook()
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
C = []

C.append(md("""# Do borrowers' own words predict default? A replication of "When Words Sweat"

**Paper:** Netzer, Lemaire & Herzenstein (2019), *When Words Sweat: Identifying Signals for Loan Default in the Text of Loan Applications*, Journal of Marketing Research.

**Their claim:** the text borrowers write when they ask for a loan predicts default *beyond* the financial and credit information the lender already has.

**What I did:** tested the same claim on a different platform (they used Prosper; I use LendingClub), on an out-of-time split, against a deliberately hard baseline that already includes the lender's own grade and interest rate. Then I asked whether modern text models (FinBERT, sentence embeddings, a fine-tuned transformer) find more signal than plain word counts.

All outputs are saved in this notebook. The models themselves live in `src/wbd/models/replication.py` (Part A, word counts) and `notebooks/03b_embeddings_colab.ipynb` + `src/wbd/models/replication_embeddings.py` (Part B, transformers on a Colab T4).

## The story in one minute

1. **Yes, text adds signal, and it is small.** Adding the loan description to a LightGBM model on financial data raises out-of-time AUC from 0.690 to 0.696 (+0.006, 95% CI +0.004 to +0.009). It is statistically reliable on 52,346 test loans.
2. **The words make sense.** After controlling for financials, *need, bills, food, minimum payments, hopefully* go with default; *college, graduate, salary, saving, repaid* go with repayment.
3. **Off-the-shelf FinBERT is the worst text model here, and its sentiment score has no signal at all** (AUC 0.49). It learned the tone of financial news, not the language of household hardship.
4. **Fine-tuning fixes that:** a FinBERT fine-tuned on default reaches the best text-only AUC (0.608).
5. **Why this matters for the product:** application text is a weak signal because borrowers write it to get funded. Text written *after* a missed payment is where hardship actually shows up, and the useful part is *what happened* (job loss, medical bill, payday change), not the tone. That is what the hardship extractor in the next step is built to capture."""))

C.append(code("""import json, numpy as np, pandas as pd, matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import roc_auc_score
from wbd.config import ROOT, INTERIM, PROCESSED, FIGURES
from wbd.models.replication import load_sample, ks
R = ROOT / "reports"
FIGURES.mkdir(parents=True, exist_ok=True)

# Palette (validated reference palette): one hue for single series, blue<->red for repay<->default
BLUE, RED, INK, INK2, GRID, BASE = "#257de0", "#ec4647", "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({"font.size": 11, "axes.edgecolor": BASE, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
                     "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight"})
def title(ax, t, sub=None):
    ax.set_title(t, loc="left", fontsize=13, color=INK, pad=22 if sub else 10, fontweight="semibold")
    if sub: ax.text(0, 1.02, sub, transform=ax.transAxes, fontsize=10, color=INK2, va="bottom")"""))

C.append(md("""## 1. Data: where the text is

LendingClub let borrowers write a free-text description until 2014, then dropped the field. So the replication uses loans issued 2007-2014 that had finished (paid off or charged off) and had a description of at least 5 words. Text was PII-masked first (`src/wbd/data/pii.py`, 28 unit tests). 60-month loans issued in 2014 were dropped because only 97.5% had finished by the data cut-off, and keeping only the finished ones would over-count defaults."""))

C.append(code("""cov = pd.read_csv(INTERIM / "desc_coverage_by_year.csv").set_index("issue_year")
fig, ax = plt.subplots(figsize=(8, 3.6))
ax.bar(cov.index, cov["pct_text"] * 100, color=BLUE, width=0.7)
for x, v in cov["pct_text"].items():
    if v > 0.001: ax.text(x, v * 100 + 2, f"{v:.0%}", ha="center", fontsize=9, color=INK2)
ax.text(2016.5, 8, "field removed\\nfrom the application", ha="center", fontsize=9, color=INK2)
ax.set_ylim(0, 110); ax.set_ylabel("% of loans"); ax.set_xticks(cov.index)
ax.grid(axis="x", visible=False)
title(ax, "Share of LendingClub loans with a borrower description", "description of 5+ words, by issue year")
fig.savefig(FIGURES / "rep_text_coverage.png"); plt.show()

df = load_sample()
tr, te = df["issue_year"] <= 2012, df["issue_year"] >= 2013
pd.DataFrame({"loans": [tr.sum(), te.sum()], "default rate": [df.loc[tr, "default"].mean(), df.loc[te, "default"].mean()]},
             index=["train 2007-2012", "test 2013-2014 (out of time)"]).style.format({"loans": "{:,}", "default rate": "{:.1%}"})"""))

C.append(md("""## 2. Design

| | Choice | Why |
|---|---|---|
| Split | train on 2007-2012, test on 2013-2014 | a model is always used on *future* loans; random splits flatter it |
| Baseline features | 18 numeric + 3 categorical: FICO, DTI, income, credit history, inquiries, utilisation, **LendingClub sub-grade and interest rate**, term, purpose, ... | the lender's own grade already prices most of the risk, so text has to beat a strong model |
| Text features | TF-IDF uni/bigrams (Part A); FinBERT, BGE-base, MiniLM embeddings and fine-tuned FinBERT (Part B) | from the paper's bag-of-words up to current transformer methods |
| How text enters LightGBM | one text score per loan, made out-of-fold on the training years | stops the text model from leaking its own training labels into the GBM |
| Metric | AUC and KS on the test years; 95% CI for the AUC *difference* from 1,000 paired bootstrap resamples | the question is "is the lift real", so I test the difference, not each AUC separately |"""))

C.append(md("## 3. Result: does text add anything beyond financials?"))
C.append(code("""lift_a = json.loads((R / "replication_lift.json").read_text())["lifts"]
lift_b = json.loads((R / "replication_embeddings_colab.json").read_text())
lift_m = json.loads((R / "replication_embeddings_minilm_local.json").read_text())
rows = [("TF-IDF in logistic regression", lift_a["LR-text vs LR-fin"]),
        ("FinBERT sentiment (3 probabilities)", lift_b["FinBERT-sentiment"]),
        ("FinBERT embeddings", lift_b["FinBERT"]),
        ("MiniLM-L6 embeddings", lift_m["MiniLM-L6 (CPU)"]),
        ("TF-IDF score in LightGBM", lift_a["GBM-text vs GBM-fin"]),
        ("BGE-base embeddings", lift_b["BGE-base"])]
L = pd.DataFrame([{"text representation": n, "AUC lift": v["delta_auc"], "ci_lo": v["ci95"][0], "ci_hi": v["ci95"][1]} for n, v in rows])

fig, ax = plt.subplots(figsize=(8.5, 3.9))
y = np.arange(len(L))
ax.hlines(y, L["ci_lo"], L["ci_hi"], color=BLUE, linewidth=2)
ax.scatter(L["AUC lift"], y, s=60, color=BLUE, zorder=3, edgecolor="white", linewidth=2)
ax.axvline(0, color=BASE, linewidth=1.2)
for yi, r in L.iterrows():
    ax.text(r["ci_hi"] + 0.0003, yi, f"+{r['AUC lift']:.4f}", va="center", fontsize=9, color=INK2)
ax.set_yticks(y, L["text representation"]); ax.grid(axis="y", visible=False)
ax.set_xlabel("change in out-of-time AUC vs the same model without text (95% CI)")
ax.set_xlim(-0.003, 0.0115)
title(ax, "Adding the borrower's text to a financial-data model", "test loans 2013-2014, n = 52,346; baseline AUC 0.689-0.690")
fig.savefig(FIGURES / "rep_auc_lift.png"); plt.show()
L.round(4)"""))

C.append(md("""**Reading it:** every interval to the right of zero is a real improvement. Five of six are. The two that matter most are the TF-IDF score in LightGBM (+0.006) and BGE-base (+0.007): a general sentence-embedding model is only marginally better than counting words. The lift is not significant in plain logistic regression, which suggests the text signal interacts with the financials (it matters more for some borrowers than others) rather than adding linearly.

For scale: an AUC of 0.690 → 0.696 is about a 3% improvement in the part of the AUC above chance ((0.696 − 0.5) / (0.690 − 0.5) = 1.03). Useful, not transformative."""))

C.append(md("## 4. Text on its own: which representation carries the most signal?"))
C.append(code("""m_a = pd.read_csv(R / "replication_metrics.csv").set_index("model")
m_b = pd.read_csv(R / "replication_embeddings_colab.csv").set_index("model")
m_m = pd.read_csv(R / "replication_embeddings_minilm_local.csv").set_index("model")
ft = pd.read_parquet(PROCESSED / "embeddings/private/embeddings/finbert_ft_test.parquet")
t = df.loc[te, ["id", "default"]].assign(id=lambda d: d["id"].astype(str)).merge(ft, on="id")
ft_auc = roc_auc_score(t["default"], t["p_finetuned"])
T = pd.DataFrame({"text-only AUC": {
    "FinBERT sentiment": m_b.loc["Text-only FinBERT-sentiment", "auc"],
    "FinBERT embeddings (frozen)": m_b.loc["Text-only FinBERT", "auc"],
    "TF-IDF uni+bigrams": m_a.loc["Text-only", "auc"],
    "MiniLM-L6 embeddings": m_m.loc["Text-only MiniLM-L6 (CPU)", "auc"],
    "BGE-base embeddings": m_b.loc["Text-only BGE-base", "auc"],
    "FinBERT fine-tuned on default": ft_auc}})
(R / "replication_finetune.json").write_text(json.dumps({"finbert_finetuned_text_only_auc": ft_auc,
                                                         "ks": ks(t["default"], t["p_finetuned"]), "n_test": len(t)}, indent=2))

fig, ax = plt.subplots(figsize=(8.5, 3.6))
y = np.arange(len(T))
ax.barh(y, T["text-only AUC"] - 0.5, left=0.5, color=BLUE, height=0.6)
ax.axvline(0.5, color=BASE, linewidth=1.2)
for yi, v in enumerate(T["text-only AUC"]):
    ax.text(max(v, 0.5) + 0.002, yi, f"{v:.3f}", va="center", fontsize=9, color=INK2)
ax.text(0.501, len(T) - 0.35, "0.5 = coin flip", fontsize=9, color=INK2, va="center")
ax.set_ylim(-0.6, len(T) - 0.1)
ax.set_yticks(y, T.index); ax.set_xlim(0.48, 0.63); ax.grid(axis="y", visible=False)
ax.set_xlabel("out-of-time AUC using the text alone")
title(ax, "How much default signal each text model finds", "no financial features; test loans 2013-2014")
fig.savefig(FIGURES / "rep_text_only.png"); plt.show()
T.round(4)"""))

C.append(md("""**Reading it:**
- **FinBERT's sentiment score is useless here (0.494).** FinBERT was trained to tell whether a *news sentence about a company* is positive or negative. "I need this loan to pay my bills" is not negative in that sense, and the tone of a loan request is simply not credit risk.
- **Frozen FinBERT embeddings are the weakest embedding (0.581)**, below plain word counts. Domain-specific does not mean task-specific: its domain is the analyst report, not the household.
- **Fine-tuning FinBERT on the default label gives the best text-only model (0.608).** The architecture is fine; it needed to learn this task.
- Caveat: the fine-tuned model was scored only on the test years (training it out-of-fold for stacking would take ~5× the GPU time), so it is compared text-only, not inside the LightGBM."""))

C.append(md("## 5. Which words? (associations after controlling for financials)"))
C.append(code("""terms = pd.read_csv(R / "replication_top_terms.csv")
# keep readable single words / clear phrases; drop bigram fragments like "have with", "it to"
STOP_FRAG = {"have with", "have some", "up with", "it to", "are at", "the one", "thats", "why", "just one", "00 per",
             "off the", "than", "but", "as", "debt in", "debt from", "use this", "get it", "me pay", "year", "three",
             "credit is", "new", "is stable", "debt into", "payoff all", "payment instead", "one place", "off two", "moved",
             # ambiguous on their own (and "hoping" vs "hopefully" on opposite sides is noise, not a finding)
             "hoping", "cc", "opening"}
k = terms[~terms["term"].isin(STOP_FRAG)]
top = pd.concat([k[k.direction == "default"].nlargest(10, "coef"), k[k.direction == "repay"].nsmallest(10, "coef")])
top = top.sort_values("coef")
fig, ax = plt.subplots(figsize=(8, 5.6))
colors = [RED if c > 0 else BLUE for c in top["coef"]]
ax.barh(top["term"], top["coef"], color=colors, height=0.65)
ax.axvline(0, color=BASE, linewidth=1.2); ax.grid(axis="y", visible=False)
ax.set_xlabel("coefficient in the joint model (TF-IDF weight, net of financial features)")
ax.text(0.98, 0.04, "more likely to DEFAULT  →", transform=ax.transAxes, ha="right", color=INK2, fontsize=10)
ax.text(0.02, 0.96, "←  more likely to REPAY", transform=ax.transAxes, ha="left", color=INK2, fontsize=10, va="top")
title(ax, "Words in the loan description and default risk", "terms used in 100+ training descriptions; logistic regression with financial controls")
fig.savefig(FIGURES / "rep_terms.png"); plt.show()"""))

C.append(md("""**Reading it:** the default side is *food, business, need, bills, minimum payments, consolidate bills, retired, hopefully*: immediate pressure, hope rather than a plan, and an income that may be fixed. The repayment side is *college, motorcycle, salary, strong, pool, car loan, graduate, saving, repaid*: steady pay, a track record, and discretionary purchases. (*business* partly overlaps the loan-purpose field already in the model; the coefficient is what the word adds on top.) This matches the paper's qualitative finding that hardship language signals default and education and stability language signals repayment (check the exact word tables in the paper).

These are associations, not causes, and single coefficients are noisy. The pattern across many words is the evidence, not any one word.

### A fairness warning the data hands us
*retired* and *college / graduate* are close proxies for **age** and **education**. Under ECOA / Regulation B, age is a protected basis, and a credit decision that leans on these words can create disparate-impact risk. This is the reason the product uses text **only to choose a collections treatment** (which payment plan, which message, when to call) and **never for approval or pricing**."""))

C.append(md("""## 6. Limitations (stated plainly)

- **Different platform and era.** The paper used Prosper; this is LendingClub 2007-2014. Ranking agreement, not identical numbers, is the realistic test.
- **Application text ≠ collections text.** Borrowers write descriptions to get funded, so they are curated and optimistic. The product works on text written *after* a missed payment. This replication shows that borrower text carries risk signal; it does **not** estimate how well the collections model will perform.
- **Selection.** Borrowers who wrote a description defaulted less (15.5% vs 17.5% for those who did not), so the sample is not all of LendingClub.
- **Fine-tuned FinBERT** is compared text-only on the test years, not stacked into the LightGBM.
- **Hyperparameters** were fixed sensible values here, not tuned; tuning with Optuna and time-based CV comes in the roll-rate model (Step 5).

## 7. What this means for the build

The text signal is real but small when it is *tone*, and larger when a model learns *the task*. Collections conversations contain far more task-relevant content than a loan pitch: a reason for the miss, whether it is temporary, a date the borrower expects to pay. So the next step does not score sentiment. It uses an LLM to **extract hardship structure** (type, temporary vs permanent, stated ability and intent to pay, vulnerability flags), validates those labels against hand-checked examples, and distils them into a cheap classifier."""))

nb["cells"] = C
nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3"}}
nbf.write(nb, out)
print("wrote", out)
