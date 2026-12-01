"""Replication of Netzer, Lemaire & Herzenstein (2019), "When Words Sweat".

Question: does the borrower's own text predict default beyond financial and
credit-file data (including the lender's own grade and interest rate)?

The paper used Prosper data; this is a replication on a second platform
(LendingClub). Out-of-time design: train on loans issued 2007-2012, test on
2013-2014. Text is the PII-masked loan description.

Models (each pair differs only by the text):
  LR-fin    logistic regression, financial features
  LR-text   + TF-IDF uni/bigrams of the description (joint sparse model)
  GBM-fin   LightGBM, financial features
  GBM-text  + out-of-fold TF-IDF text score + simple text statistics
"""
from __future__ import annotations

import json

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from wbd.config import FIGURES, PROCESSED, ROOT, SEED
from wbd.features.financial import CATEGORICAL, NUMERIC, build_financial

REPORTS = ROOT / "reports"
TRAIN_YEARS, TEST_YEARS = range(2007, 2013), range(2013, 2015)


def load_sample() -> pd.DataFrame:
    df = pd.read_parquet(PROCESSED / "lendingclub_text.parquet")
    df = df[df["issue_year"].between(2007, 2014)]
    # 60-month 2014 loans were only 97.5% resolved by the data cut-off: drop to avoid outcome bias
    df = df[~((df["issue_year"] == 2014) & df["term"].astype(str).str.contains("60"))]
    return df.reset_index(drop=True)


def text_stats(text: pd.Series) -> pd.DataFrame:
    words = text.str.split()
    return pd.DataFrame({
        "txt_words": words.str.len(),
        "txt_avg_word_len": text.str.replace(r"\s", "", regex=True).str.len() / words.str.len().clip(lower=1),
        "txt_pct_caps": text.str.count(r"[A-Z]") / text.str.len().clip(lower=1),
        "txt_n_excl": text.str.count("!"),
        "txt_n_money": text.str.count(r"\$\s?\d"),
        "txt_first_person": text.str.lower().str.count(r"\b(?:i|me|my|mine)\b") / words.str.len().clip(lower=1),
    }, index=text.index)


def ks(y, p) -> float:
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))


def paired_bootstrap(y, p_base, p_new, n=1000, seed=SEED):
    """Bootstrap CI for AUC(new) - AUC(base) on the same test loans."""
    rng = np.random.default_rng(seed)
    y, p_base, p_new = map(np.asarray, (y, p_base, p_new))
    deltas = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        deltas.append(roc_auc_score(y[i], p_new[i]) - roc_auc_score(y[i], p_base[i]))
    d = np.array(deltas)
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)), float((d <= 0).mean())


def main() -> None:
    REPORTS.mkdir(exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    df = load_sample()
    X_fin = build_financial(df)
    y = df["default"].to_numpy()
    tr = df["issue_year"].isin(TRAIN_YEARS).to_numpy()
    te = df["issue_year"].isin(TEST_YEARS).to_numpy()
    print(f"train {tr.sum():,} (default {y[tr].mean():.1%})   test {te.sum():,} (default {y[te].mean():.1%})")

    pre = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=50), CATEGORICAL),
    ])
    F_tr = pre.fit_transform(X_fin[tr])
    F_te = pre.transform(X_fin[te])

    tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=20, max_features=30_000,
                            sublinear_tf=True, strip_accents="unicode", lowercase=True)
    T_tr = tfidf.fit_transform(df.loc[tr, "text"])
    T_te = tfidf.transform(df.loc[te, "text"])

    preds = {}
    # 1) LR financial only
    lr_fin = LogisticRegression(C=1.0, max_iter=2000)
    lr_fin.fit(F_tr, y[tr])
    preds["LR-fin"] = lr_fin.predict_proba(F_te)[:, 1]

    # 2) LR financial + TF-IDF (joint model, so word weights are net of financials)
    lr_txt = LogisticRegression(C=0.5, max_iter=4000)
    lr_txt.fit(sparse.hstack([F_tr, T_tr]).tocsr(), y[tr])
    preds["LR-text"] = lr_txt.predict_proba(sparse.hstack([F_te, T_te]).tocsr())[:, 1]

    # 3) LightGBM financial only
    G = X_fin.copy()
    for c in CATEGORICAL:
        G[c] = G[c].astype("category")
    params = dict(n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=100,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                  random_state=SEED, verbose=-1)
    gbm_fin = lgb.LGBMClassifier(**params).fit(G[tr], y[tr])
    preds["GBM-fin"] = gbm_fin.predict_proba(G[te])[:, 1]

    # 4) LightGBM + out-of-fold text score (text-only LR on TF-IDF) + text stats
    oof = np.zeros(tr.sum())
    skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
    for a, b in skf.split(T_tr, y[tr]):
        m = LogisticRegression(C=0.5, max_iter=4000).fit(T_tr[a], y[tr][a])
        oof[b] = m.predict_proba(T_tr[b])[:, 1]
    txt_lr = LogisticRegression(C=0.5, max_iter=4000).fit(T_tr, y[tr])
    G2 = pd.concat([G, text_stats(df["text"])], axis=1)
    G2["txt_score"] = np.nan
    G2.loc[tr, "txt_score"] = oof
    G2.loc[te, "txt_score"] = txt_lr.predict_proba(T_te)[:, 1]
    gbm_txt = lgb.LGBMClassifier(**params).fit(G2[tr], y[tr])
    preds["GBM-text"] = gbm_txt.predict_proba(G2[te])[:, 1]
    preds["Text-only"] = G2.loc[te, "txt_score"].to_numpy()

    yt = y[te]
    rows = []
    for name, p in preds.items():
        rows.append({"model": name, "auc": roc_auc_score(yt, p), "ks": ks(yt, p), "brier": brier_score_loss(yt, p)})
    res = pd.DataFrame(rows)
    lifts = {}
    for base, new in (("LR-fin", "LR-text"), ("GBM-fin", "GBM-text")):
        lo, hi, p_le0 = paired_bootstrap(yt, preds[base], preds[new])
        d = roc_auc_score(yt, preds[new]) - roc_auc_score(yt, preds[base])
        lifts[f"{new} vs {base}"] = {"delta_auc": d, "ci95": [lo, hi], "share_boot_le0": p_le0}
    print(res.to_string(index=False, float_format="%.4f"))
    print(json.dumps(lifts, indent=2))

    # Decile view: default rate by predicted-risk decile, best text model vs its baseline
    dec = pd.DataFrame({"y": yt, "fin": preds["GBM-fin"], "txt": preds["GBM-text"]})
    for c in ("fin", "txt"):
        dec[f"{c}_dec"] = pd.qcut(dec[c].rank(method="first"), 10, labels=range(1, 11))
    decile = pd.DataFrame({
        "decile": range(1, 11),
        "default_rate_fin": dec.groupby("fin_dec", observed=True)["y"].mean().values,
        "default_rate_text": dec.groupby("txt_dec", observed=True)["y"].mean().values,
    })
    print(decile.to_string(index=False, float_format="%.3f"))

    # Word-level evidence (paper's Table-style): joint LR coefficients on TF-IDF terms,
    # i.e. associations with default after controlling for the financial features.
    n_fin = F_tr.shape[1]
    coef = lr_txt.coef_[0][n_fin:]
    vocab = np.array(tfidf.get_feature_names_out())
    dfreq = np.asarray((T_tr > 0).sum(axis=0)).ravel()
    words = pd.DataFrame({"term": vocab, "coef": coef, "doc_freq": dfreq})
    words = words[words["doc_freq"] >= 100]
    top_risk = words.nlargest(25, "coef")
    top_safe = words.nsmallest(25, "coef")
    print("\nTerms most associated with DEFAULT (net of financials):\n", top_risk.to_string(index=False))
    print("\nTerms most associated with REPAYMENT (net of financials):\n", top_safe.to_string(index=False))

    res.to_csv(REPORTS / "replication_metrics.csv", index=False)
    decile.to_csv(REPORTS / "replication_deciles.csv", index=False)
    pd.concat([top_risk.assign(direction="default"), top_safe.assign(direction="repay")]).to_csv(
        REPORTS / "replication_top_terms.csv", index=False)
    (REPORTS / "replication_lift.json").write_text(json.dumps({
        "n_train": int(tr.sum()), "n_test": int(te.sum()),
        "default_rate_train": float(y[tr].mean()), "default_rate_test": float(yt.mean()),
        "lifts": lifts}, indent=2))


if __name__ == "__main__":
    main()
