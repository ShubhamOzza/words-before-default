"""Profile how much usable borrower text LendingClub actually has, and where."""
import pandas as pd

from wbd.config import INTERIM
from wbd.data.lendingclub import load

MIN_WORDS = 5  # shorter than this is not a real explanation ("debt consolidation")


def main() -> None:
    df = load()
    df["has_text"] = df["desc_words"] >= MIN_WORDS
    print(f"rows: {len(df):,}   resolved (paid or charged off): {df['resolved'].sum():,}")
    print(f"desc non-empty: {(df['desc_words'] > 0).mean():.1%}   desc >= {MIN_WORDS} words: {df['has_text'].mean():.1%}\n")

    by_year = df.groupby("issue_year").agg(
        loans=("id", "size"),
        pct_text=("has_text", "mean"),
        median_words=("desc_words", lambda s: s[s >= MIN_WORDS].median()),
    )
    print("By issue year")
    print(by_year.to_string(formatters={"pct_text": "{:.1%}".format, "loans": "{:,}".format}), "\n")

    r = df[df["resolved"] & df["has_text"]]
    print(f"Modelling sample (resolved AND desc >= {MIN_WORDS} words): {len(r):,} loans, "
          f"default rate {r['default'].mean():.1%}")
    print(r.groupby("issue_year")["default"].agg(["size", "mean"])
          .rename(columns={"size": "loans", "mean": "default_rate"})
          .to_string(formatters={"default_rate": "{:.1%}".format}), "\n")

    res = df[df["resolved"]]
    print("Default rate, resolved loans 2007-2014: with text vs without")
    sub = res[res["issue_year"] <= 2014]
    print(sub.groupby("has_text")["default"].agg(["size", "mean"]).to_string(), "\n")

    print("Sample texts (random, cleaned):")
    for t in r["desc_clean"].sample(5, random_state=1):
        print(" -", t[:220])

    by_year.to_csv(INTERIM / "desc_coverage_by_year.csv")


if __name__ == "__main__":
    main()
