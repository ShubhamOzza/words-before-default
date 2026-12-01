"""Load the LendingClub 2007-2018 accepted-loans file into a compact interim table.

Only the columns needed for the "When Words Sweat" replication are kept:
borrower text (desc, title, emp_title), the financial and credit controls,
and the outcome. Everything else in the 151-column file is dropped.
"""
from __future__ import annotations

import re

import pandas as pd

from wbd.config import INTERIM, RAW

RAW_FILE = RAW / "accepted_2007_to_2018Q4.csv.gz"
OUT_FILE = INTERIM / "lendingclub_core.parquet"

COLUMNS = [
    "id", "issue_d", "loan_status",
    # borrower text
    "desc", "title", "emp_title", "purpose",
    # loan terms
    "loan_amnt", "term", "int_rate", "installment", "grade", "sub_grade",
    # borrower financials and credit file
    "emp_length", "home_ownership", "annual_inc", "verification_status",
    "dti", "delinq_2yrs", "fico_range_low", "fico_range_high",
    "inq_last_6mths", "open_acc", "pub_rec", "revol_bal", "revol_util",
    "total_acc", "earliest_cr_line", "addr_state",
]

# Final outcomes only. "Current" / "Late" / "In Grace Period" loans have not
# resolved yet and are excluded from any default model.
DEFAULT_STATUSES = {
    "Charged Off",
    "Default",
    "Does not meet the credit policy. Status:Charged Off",
}
PAID_STATUSES = {
    "Fully Paid",
    "Does not meet the credit policy. Status:Fully Paid",
}

# LendingClub wraps each borrower note as "Borrower added on 12/31/11 > text <br>".
_PREFIX = re.compile(r"Borrower added on \d{2}/\d{2}/\d{2}\s*>\s*", re.I)
_HTML = re.compile(r"<br\s*/?>|<[^>]+>", re.I)
_WS = re.compile(r"\s+")


def clean_desc(text: object) -> str:
    """Strip LendingClub's 'Borrower added on' wrappers and HTML; return '' if empty."""
    if not isinstance(text, str):
        return ""
    text = _PREFIX.sub(" ", text)
    text = _HTML.sub(" ", text)
    return _WS.sub(" ", text).strip()


def build(chunksize: int = 250_000) -> pd.DataFrame:
    parts = []
    text_cols = {c: "string" for c in ("id", "desc", "title", "emp_title", "issue_d", "earliest_cr_line")}
    for chunk in pd.read_csv(RAW_FILE, usecols=COLUMNS, dtype=text_cols, chunksize=chunksize, low_memory=False):
        chunk = chunk[chunk["id"].str.isdigit().fillna(False)]  # drop trailing summary rows
        parts.append(chunk)
    df = pd.concat(parts, ignore_index=True)

    df["issue_d"] = pd.to_datetime(df["issue_d"], format="%b-%Y")
    df["issue_year"] = df["issue_d"].dt.year
    df["desc_clean"] = df["desc"].map(clean_desc)
    df["desc_words"] = df["desc_clean"].str.split().str.len().fillna(0).astype(int)
    df["resolved"] = df["loan_status"].isin(DEFAULT_STATUSES | PAID_STATUSES)
    df["default"] = df["loan_status"].isin(DEFAULT_STATUSES).astype("int8")

    INTERIM.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT_FILE, index=False)
    return df


def load() -> pd.DataFrame:
    return pd.read_parquet(OUT_FILE) if OUT_FILE.exists() else build()


if __name__ == "__main__":
    out = build()
    print(f"saved {len(out):,} rows x {out.shape[1]} cols -> {OUT_FILE}")
