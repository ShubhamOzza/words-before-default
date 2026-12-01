"""Agreement between two hardship label sets (reference vs candidate) on their common ids.

Single-choice fields: accuracy and Cohen's kappa (chance-corrected agreement).
List fields (vulnerability, reg_f_concern): micro precision / recall / F1 over (id, label) pairs,
plus per-label F1, because a list can be partly right.

Usage:
    python -m wbd.labeling.agreement REF.jsonl CAND.jsonl [CAND2.jsonl ...]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score

from wbd.features import hardship_schema as hs

SINGLE = ["hardship_type", "duration", "ability_to_pay", "intent_to_pay", "requested_remedy", "distress"]
LISTS = ["vulnerability", "reg_f_concern"]
V1_ABILITY = {"none": "cannot_pay"}     # v1 schema used "none" for what v2 calls cannot_pay


def load(path: str | Path) -> pd.DataFrame:
    recs = [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
    df = pd.DataFrame(recs)
    df["id"] = df["id"].astype(str)
    if "ability_to_pay" in df:
        df["ability_to_pay"] = df["ability_to_pay"].replace(V1_ABILITY)
    # apply the same deterministic consistency rules to every source (v1 labels predate them)
    norm = [hs.normalize(r) for r in df.to_dict("records")]
    out = pd.DataFrame(norm)
    out["id"] = df["id"].values
    return out.set_index("id")


def _list_scores(ref: pd.Series, cand: pd.Series, labels: list[str]) -> dict:
    pairs_ref = {(i, l) for i, ls in ref.items() for l in ls}
    pairs_cand = {(i, l) for i, ls in cand.items() for l in ls}
    tp = len(pairs_ref & pairs_cand)
    p = tp / len(pairs_cand) if pairs_cand else float("nan")
    r = tp / len(pairs_ref) if pairs_ref else float("nan")
    f = 2 * p * r / (p + r) if p == p and r == r and (p + r) else float("nan")
    per = {}
    for l in labels:
        a = {i for i, x in pairs_ref if x == l}
        b = {i for i, x in pairs_cand if x == l}
        if a or b:
            per[l] = {"ref_n": len(a), "cand_n": len(b), "f1": round(2 * len(a & b) / (len(a) + len(b)), 3)}
    exact = (ref.apply(tuple) == cand.apply(tuple)).mean()
    return {"precision": round(p, 3), "recall": round(r, 3), "f1": round(f, 3),
            "exact_set_match": round(float(exact), 3), "per_label": per}


def compare(ref: pd.DataFrame, cand: pd.DataFrame) -> dict:
    ids = ref.index.intersection(cand.index)
    a, b = ref.loc[ids], cand.loc[ids]
    res = {"n": len(ids)}
    for f in SINGLE:
        res[f] = {"accuracy": round(float((a[f] == b[f]).mean()), 3),
                  "kappa": round(float(cohen_kappa_score(a[f], b[f])), 3)}
    for f in LISTS:
        res[f] = _list_scores(a[f], b[f], hs.LIST_FIELDS[f])
    return res


def summary_table(results: dict[str, dict]) -> pd.DataFrame:
    rows = {}
    for name, r in results.items():
        row = {"n": r["n"]}
        for f in SINGLE:
            row[f"{f} acc"] = r[f]["accuracy"]
            row[f"{f} κ"] = r[f]["kappa"]
        for f in LISTS:
            row[f"{f} F1"] = r[f]["f1"]
        rows[name] = row
    return pd.DataFrame(rows).T


def main(argv: list[str]) -> None:
    ref = load(argv[0])
    results = {Path(p).stem: compare(ref, load(p)) for p in argv[1:]}
    pd.set_option("display.width", 200)
    print(summary_table(results).T.to_string())
    for name, r in results.items():
        for f in LISTS:
            print(f"\n{name} {f} per label:", r[f]["per_label"])


if __name__ == "__main__":
    main(sys.argv[1:])
