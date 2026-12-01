"""Part B of the replication: do transformer embeddings beat TF-IDF?

Reads embeddings produced by notebooks/03b_embeddings_colab.ipynb (downloaded
from the private HF dataset repo), turns each embedding set into an
out-of-fold text score with logistic regression, and adds it to the same
LightGBM financial model used in Part A. Same out-of-time split.

Usage: python -m wbd.models.replication_embeddings [--local-minilm]
  --local-minilm  compute small all-MiniLM-L6-v2 embeddings on CPU instead
                  (pipeline check while the Colab run is pending)
"""
from __future__ import annotations

import argparse
import json

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from wbd.config import PROCESSED, SEED
from wbd.features.financial import CATEGORICAL, build_financial
from wbd.models.replication import REPORTS, TEST_YEARS, TRAIN_YEARS, ks, load_sample, paired_bootstrap

REPO = "ShubhamOza/words-before-default"
EMB_DIR = PROCESSED / "embeddings"
GBM_PARAMS = dict(n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=100,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                  random_state=SEED, verbose=-1)


def fetch_colab_embeddings() -> dict[str, np.ndarray]:
    from huggingface_hub import snapshot_download
    snapshot_download(REPO, repo_type="dataset", allow_patterns=["private/embeddings/*"], local_dir=EMB_DIR)
    d = EMB_DIR / "private" / "embeddings"
    ids = np.load(d / "ids.npy", allow_pickle=True)
    sets = {"FinBERT": np.load(d / "finbert_mean.npy"), "BGE-base": np.load(d / "bge_base.npy")}
    sets["FinBERT-sentiment"] = np.load(d / "finbert_sentiment.npy")
    return ids, sets


def local_minilm(texts: list[str]) -> np.ndarray:
    from sentence_transformers import SentenceTransformer
    cache = EMB_DIR / "minilm_local.npy"
    if cache.exists():
        return np.load(cache)
    m = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
    e = m.encode(texts, batch_size=128, normalize_embeddings=True, show_progress_bar=True).astype(np.float16)
    EMB_DIR.mkdir(parents=True, exist_ok=True)
    np.save(cache, e)
    return e


def oof_score(E: np.ndarray, y: np.ndarray, tr: np.ndarray, te: np.ndarray) -> np.ndarray:
    E = E.astype(np.float32)
    mu, sd = E[tr].mean(0), E[tr].std(0) + 1e-6
    E = (E - mu) / sd
    score = np.full(len(y), np.nan)
    tri = np.where(tr)[0]
    for a, b in StratifiedKFold(5, shuffle=True, random_state=SEED).split(tri, y[tri]):
        m = LogisticRegression(C=0.05, max_iter=3000).fit(E[tri[a]], y[tri[a]])
        score[tri[b]] = m.predict_proba(E[tri[b]])[:, 1]
    m = LogisticRegression(C=0.05, max_iter=3000).fit(E[tr], y[tr])
    score[te] = m.predict_proba(E[te])[:, 1]
    return score


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--local-minilm", action="store_true")
    args = ap.parse_args()

    df = load_sample()
    y = df["default"].to_numpy()
    tr = df["issue_year"].isin(TRAIN_YEARS).to_numpy()
    te = df["issue_year"].isin(TEST_YEARS).to_numpy()

    if args.local_minilm:
        sets = {"MiniLM-L6 (CPU)": local_minilm(df["text"].tolist())}
    else:
        ids, sets = fetch_colab_embeddings()
        order = pd.Series(np.arange(len(ids)), index=ids.astype(str))
        idx = order.reindex(df["id"].astype(str)).to_numpy()
        assert not np.isnan(idx).any(), "embedding ids do not match the sample"
        sets = {k: v[idx.astype(int)] for k, v in sets.items()}

    G = build_financial(df)
    for c in CATEGORICAL:
        G[c] = G[c].astype("category")
    base = lgb.LGBMClassifier(**GBM_PARAMS).fit(G[tr], y[tr]).predict_proba(G[te])[:, 1]
    rows = [{"model": "GBM-fin", "auc": roc_auc_score(y[te], base), "ks": ks(y[te], base)}]
    lifts = {}
    for name, E in sets.items():
        s = oof_score(E, y, tr, te)
        G2 = G.assign(txt_score=s)
        p = lgb.LGBMClassifier(**GBM_PARAMS).fit(G2[tr], y[tr]).predict_proba(G2[te])[:, 1]
        rows.append({"model": f"Text-only {name}", "auc": roc_auc_score(y[te], s[te]), "ks": ks(y[te], s[te])})
        rows.append({"model": f"GBM-fin + {name}", "auc": roc_auc_score(y[te], p), "ks": ks(y[te], p)})
        lo, hi, p_le0 = paired_bootstrap(y[te], base, p)
        lifts[name] = {"delta_auc": roc_auc_score(y[te], p) - rows[0]["auc"], "ci95": [lo, hi], "share_boot_le0": p_le0}
    res = pd.DataFrame(rows)
    print(res.to_string(index=False, float_format="%.4f"))
    print(json.dumps(lifts, indent=2))
    tag = "minilm_local" if args.local_minilm else "colab"
    res.to_csv(REPORTS / f"replication_embeddings_{tag}.csv", index=False)
    (REPORTS / f"replication_embeddings_{tag}.json").write_text(json.dumps(lifts, indent=2))


if __name__ == "__main__":
    main()
