"""Apply PII masking to both text corpora and write the processed tables.

Outputs (data/processed/):
  lendingclub_text.parquet   resolved LendingClub loans with >= 5-word desc, masked
  cfpb_narratives.parquet    CFPB installment/payday narratives, masked
  pii_audit.csv              how many items of each PII type were masked
"""
from __future__ import annotations

import re
from collections import Counter

import pandas as pd

from wbd.config import INTERIM, PROCESSED, SEED
from wbd.data.lendingclub import load as load_lc
from wbd.data.pii import mask

MIN_WORDS = 5


def _mask_series(s: pd.Series) -> tuple[pd.Series, Counter]:
    total: Counter = Counter()
    out = []
    for t in s.fillna(""):
        m, c = mask(t, return_counts=True)
        out.append(m)
        total.update(c)
    return pd.Series(out, index=s.index), total


def main() -> None:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    audit = []

    lc = load_lc()
    lc = lc[lc["resolved"] & (lc["desc_words"] >= MIN_WORDS)].copy()
    lc["text"], c_lc = _mask_series(lc["desc_clean"])
    lc = lc.drop(columns=["desc", "desc_clean"])  # keep only the masked text
    lc.to_parquet(PROCESSED / "lendingclub_text.parquet", index=False)
    audit += [{"corpus": "lendingclub", "tag": k, "count": v} for k, v in c_lc.items()]
    print(f"LendingClub: {len(lc):,} texts masked  {dict(c_lc)}")

    cf = pd.read_parquet(INTERIM / "cfpb_narratives.parquet")
    cf["text"], c_cf = _mask_series(cf["narrative"])
    cf = cf.drop(columns=["narrative"])
    cf.to_parquet(PROCESSED / "cfpb_narratives.parquet", index=False)
    audit += [{"corpus": "cfpb", "tag": k, "count": v} for k, v in c_cf.items()]
    print(f"CFPB:        {len(cf):,} texts masked  {dict(c_cf)}")

    pd.DataFrame(audit).to_csv(PROCESSED / "pii_audit.csv", index=False)

    # Spot-check: show context around a few masks of each type, to eyeball false positives.
    both = pd.concat([lc["text"], cf["text"]])
    for tag in ("PHONE", "ACCOUNT", "CARD", "NAME", "ADDRESS"):
        hits = both[both.str.contains(rf"\[{tag}\]", regex=True)]
        print(f"\n--- [{tag}] examples ({len(hits):,} texts)")
        for t in hits.sample(min(4, len(hits)), random_state=SEED):
            i = t.find(f"[{tag}]")
            print("   ...", re.sub(r"\s+", " ", t[max(0, i - 70): i + 50]), "...")


if __name__ == "__main__":
    main()
