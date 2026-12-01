"""CFPB complaint narratives for products close to near-prime installment lending.

Source: as of Nov 2026 the CFPB public API and bulk file (files.consumerfinance.gov/
ccdb/complaints.csv.zip) no longer include the narrative column. We therefore
use a public mirror of the CFPB bulk file taken while narratives were still
published: Hugging Face dataset BEE-spoke-data/consumer-finance-complaints
(last updated 2025-12-29), which keeps CFPB's original column names.
CFPB already scrubs personal data from narratives (shown as XXXX); we still run
our own PII masking before any text goes to an LLM (see wbd.data.pii).
"""
from __future__ import annotations

import pandas as pd
from huggingface_hub import snapshot_download

from wbd.config import INTERIM, RAW

HF_REPO = "BEE-spoke-data/consumer-finance-complaints"
SNAPSHOT_DIR = RAW / "cfpb_snapshot"
OUT_FILE = INTERIM / "cfpb_narratives.parquet"
READ_COLS = ["Date received", "Product", "Sub-product", "Issue", "Sub-issue",
             "Consumer complaint narrative", "Company", "State", "Tags",
             "Company response to consumer", "Complaint ID"]

# (product, sub_products or None for all); CFPB renamed the payday/personal-loan product twice.
TARGETS = {
    "Payday loan, title loan, personal loan, or advance loan":
        {"Installment loan", "Personal line of credit", "Payday loan",
         "Earned wage access", "Other advances of future income"},
    "Payday loan, title loan, or personal loan":
        {"Installment loan", "Personal line of credit", "Payday loan"},
    "Payday loan": None,
    "Consumer Loan": {"Installment loan", "Personal line of credit"},
    "Debt collection": {"Payday loan debt", "Payday loan"},
}


def download() -> None:
    snapshot_download(HF_REPO, repo_type="dataset", local_dir=SNAPSHOT_DIR,
                      allow_patterns=["data/*.parquet", "README.md"])


def _norm(c: str) -> str:
    return c.strip().lower().replace(" ", "_").replace("-", "_").replace("?", "")


def _keep(chunk: pd.DataFrame) -> pd.Series:
    mask = pd.Series(False, index=chunk.index)
    for product, subs in TARGETS.items():
        m = chunk["product"] == product
        if subs is not None:
            m &= chunk["sub_product"].isin(subs)
        mask |= m
    return mask & chunk["consumer_complaint_narrative"].fillna("").str.len().gt(0)


def build() -> pd.DataFrame:
    shards = sorted((SNAPSHOT_DIR / "data").glob("*.parquet"))
    if not shards:
        download()
        shards = sorted((SNAPSHOT_DIR / "data").glob("*.parquet"))
    parts = []
    for shard in shards:
        chunk = pd.read_parquet(shard, columns=READ_COLS).astype("string")
        chunk.columns = [_norm(c) for c in chunk.columns]
        parts.append(chunk[_keep(chunk).fillna(False)])
    df = pd.concat(parts, ignore_index=True).drop_duplicates("complaint_id")
    df = df.rename(columns={"consumer_complaint_narrative": "narrative"})
    df["date_received"] = pd.to_datetime(df["date_received"], errors="coerce")
    df["narrative_words"] = df["narrative"].str.split().str.len()
    df = df.drop(columns=[c for c in ("zip_code",) if c in df.columns])  # not needed; avoid location detail
    INTERIM.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT_FILE, index=False)
    return df


if __name__ == "__main__":
    d = build()
    print(f"\nsaved {len(d):,} narratives -> {OUT_FILE}")
    print(d.groupby(["product", "sub_product"], dropna=False).size().to_string())
    print("\nby year:", d["date_received"].dt.year.value_counts().sort_index().to_dict())
    print("median words:", int(d["narrative_words"].median()))
    print("\ntop issues:\n", d["issue"].value_counts().head(10).to_string())
    print("\ntop companies:\n", d["company"].value_counts().head(12).to_string())
