"""Draw the CFPB sample for LLM hardship labelling and the hand-labelled gold set.

- 4,000 narratives, weighted toward issues where a borrower struggles to pay or
  deals with collections (where hardship language lives), plus a share of other
  issues so the labeller also sees "no hardship" / disputes.
- 200 of them are flagged gold=True for independent hand-labelling by the team;
  the LLM labels them too, and agreement on these measures label accuracy.
- Uploads to the PRIVATE HF dataset repo for the Colab labelling notebook.
"""
from __future__ import annotations

import pandas as pd

from wbd.config import PROCESSED, SEED

N_TOTAL, N_GOLD = 4000, 200
REPO = "ShubhamOza/words-before-default"
OUT = PROCESSED / "cfpb_label_sample.parquet"

HARDSHIP_ISSUES = {
    "Struggling to pay your loan", "Problems when you are unable to pay",
    "Can't contact lender or servicer", "Communication tactics",
    "Took or threatened to take negative or legal action", "Attempts to collect debt not owed",
    "Written notification about debt", "False statements or representation",
    "Threatened to contact someone or share information improperly",
    "Problem when making payments", "Charged fees or interest you didn't expect",
    "Struggling to repay your loan", "Improper contact or sharing of info",
    "Cont'd attempts collect debt not owed", "Disclosure verification of debt",
    "Taking/threatening an illegal action", "Payment to acct not credited",
    "Charged fees or interest I didn't expect", "Can't contact lender", "Issues with repayment",
    "Can't stop withdrawals from your bank account", "Can't stop charges to bank account",
    "Loan payment wasn't credited to your account", "Managing the loan or lease",
    "Money was taken from your bank account on the wrong day or for the wrong amount",
    "Charged bank acct wrong day or amt",
}


def main() -> None:
    df = pd.read_parquet(PROCESSED / "cfpb_narratives.parquet")
    df = df[df["narrative_words"].between(20, 1500)].copy()
    df["focus"] = df["issue"].isin(HARDSHIP_ISSUES)
    n_focus = int(N_TOTAL * 0.8)
    s = pd.concat([
        df[df["focus"]].sample(n_focus, random_state=SEED),
        df[~df["focus"]].sample(N_TOTAL - n_focus, random_state=SEED),
    ]).sample(frac=1, random_state=SEED).reset_index(drop=True)
    s["gold"] = False
    s.loc[s.sample(N_GOLD, random_state=SEED + 1).index, "gold"] = True
    s = s.rename(columns={"complaint_id": "id"})[
        ["id", "date_received", "product", "sub_product", "issue", "company", "text", "narrative_words", "gold"]]
    s.to_parquet(OUT, index=False)
    print(f"{len(s):,} sampled ({s['gold'].sum()} gold); focus share {s['issue'].isin(HARDSHIP_ISSUES).mean():.0%}")
    print(s["issue"].value_counts().head(12).to_string())
    print("median words:", int(s["narrative_words"].median()))

    from huggingface_hub import HfApi
    api = HfApi()
    assert api.repo_info(REPO, repo_type="dataset").private, "repo must be private"
    api.upload_file(path_or_fileobj=str(OUT), path_in_repo="private/cfpb_label_sample.parquet",
                    repo_id=REPO, repo_type="dataset", commit_message="CFPB sample for hardship labelling")
    print("uploaded")


if __name__ == "__main__":
    main()
