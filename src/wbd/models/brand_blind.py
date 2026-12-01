"""Brand-blind TF-IDF models: lender brand names are not borrower signals, so they are removed.

Complaints name the lender ("I called <brand> five times"), so a TF-IDF vocabulary learns brand words.
A brand word should never move a hardship, Reg F or vulnerability prediction, and a shared model should
not carry lender names. Brand words are found from the data, not from a hand list:
  a word is "brand-like" if >= 80% of its occurrences (and at least 5) are in complaints about ONE
  company (CFPB 'company' field). Generic words ("loan", "payment") are spread across many lenders.
Every vocabulary feature containing a brand-like word is dropped (its column is then always zero, so
the logistic-regression weight is unused). The RoBERTa student uses sub-word pieces and stores no
word list; it is unchanged.
The report gives counts only (it does not list the words) plus how many gold predictions changed.

Usage: python -m wbd.models.brand_blind
"""
from __future__ import annotations

import json
import re
import shutil
from collections import Counter, defaultdict

import joblib
import numpy as np
import pandas as pd

from wbd.config import MODELS, PROCESSED, ROOT

FILES = [MODELS / "distilled" / "hardship_student.joblib", MODELS / "treatment" / "vulnerability.joblib"]
TOKEN = re.compile(r"(?u)\b\w\w+\b")
MIN_COUNT, CONCENTRATION = 3, 0.80


def company_key(name: str) -> str:
    """One key per lender across legal-name variants ('OneMain Finance Corp' / 'ONEMAIN FINANCIAL HOLDINGS')."""
    m = TOKEN.search(str(name).lower())
    return m.group(0) if m else ""


def brand_tokens(texts, companies, min_count: int = MIN_COUNT, concentration: float = CONCENTRATION) -> set[str]:
    by_word: dict[str, Counter] = defaultdict(Counter)
    for t, c in zip(texts, companies):
        for w in set(TOKEN.findall(str(t).lower())):
            by_word[w][company_key(c)] += 1
    out = set()
    for w, cnt in by_word.items():
        n = sum(cnt.values())
        if n >= min_count and cnt.most_common(1)[0][1] / n >= concentration and len(cnt) >= 1:
            out.add(w)
    return out


def blind(vectorizer, tokens: set[str]) -> int:
    """Replace brand features by unmatchable placeholder keys (keeps the column count) with idf 0, so the
    column is always zero and does not affect the length normalisation of the other features."""
    drop = [f for f in vectorizer.vocabulary_ if any(w in tokens for w in f.split())]
    idf = vectorizer.idf_.copy()
    for k, f in enumerate(drop):
        j = vectorizer.vocabulary_.pop(f)
        vectorizer.vocabulary_[f"\x00{k}"] = j          # \x00 is never part of a token
        idf[j] = 0.0
    vectorizer.idf_ = idf
    if hasattr(vectorizer, "stop_words_"):
        vectorizer.stop_words_ = set()
    return len(drop)


def _gold_preds(bundle_path) -> dict:
    """Predictions on the 200 gold complaints for every TF-IDF task in a bundle (tfidf part only differs)."""
    from wbd.models import distill as D
    df, _ = D.load()
    gold = df[df["gold"]].sort_values("id")
    b = joblib.load(bundle_path)
    X = {"tfidf": b["vectorizer"].transform(gold["text"])}
    if "tasks" in b:
        if any(t["choice"]["kind"] != "tfidf" for t in b["tasks"].values()):
            X["emb"] = D.embed(gold["text"].tolist(), gold["id"].tolist())
        out = {}
        for k, t in b["tasks"].items():
            classes, P = D.proba(t["models"], X)
            out[k] = classes[P.argmax(1)]
        return out
    return {"vulnerability": b["model"].predict_proba(X["tfidf"])[:, 1] >= b["threshold"]}


def main() -> None:
    s = pd.read_parquet(PROCESSED / "cfpb_label_sample.parquet")
    tokens = brand_tokens(s["text"], s["company"])
    report = {"brand_like_words": len(tokens), "rule": f">= {CONCENTRATION:.0%} of >= {MIN_COUNT} uses in one "
                                                      "company's complaints", "files": {}}
    for f in FILES:
        backup = f.with_suffix(".pre_brand_blind.joblib")
        if not backup.exists():
            shutil.copy2(f, backup)
        before = _gold_preds(backup)
        b = joblib.load(backup)
        n0 = len(b["vectorizer"].vocabulary_)
        removed = blind(b["vectorizer"], tokens)
        b.setdefault("meta", {})["brand_blind"] = {"features_removed": removed, "vocab_before": n0}
        joblib.dump(b, f)
        after = _gold_preds(f)
        report["files"][f.name] = {"vocab_before": n0, "features_removed": removed,
                                   "gold_predictions_changed": {k: int(np.sum(np.asarray(before[k]) != np.asarray(after[k])))
                                                                for k in before}}
    (ROOT / "reports" / "brand_blind.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
