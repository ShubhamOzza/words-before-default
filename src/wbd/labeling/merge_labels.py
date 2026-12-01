"""Merge the label files of one run (main file + shard files) into data/processed/hardship_labels_<name>.parquet.

    python -m wbd.labeling.merge_labels qwen2.5-14b-instruct_v3 qwen14b

Downloads every private/labels/<tag>*.jsonl from the private HF dataset, keeps one label per complaint,
re-applies the schema rules (hardship_schema.normalize), checks that every label came from the same
model and prompt fingerprint, and adds a few sample columns for analysis.
"""
from __future__ import annotations

import json
import sys

import pandas as pd

from wbd.config import PROCESSED
from wbd.features import hardship_schema as hs
from wbd.labeling.run_labels import label_files

REPO = "ShubhamOza/words-before-default"


def merge_records(groups: list[list[dict]]) -> pd.DataFrame:
    """First label per id wins (files are given main file first). Raises if a run mixes models or prompts."""
    seen = {}
    for recs in groups:
        for r in recs:
            seen.setdefault(str(r["id"]), r)
    df = pd.DataFrame([{**hs.normalize(r), "id": i, "model": r.get("model"), "prompt_sha": r.get("prompt_sha")}
                       for i, r in seen.items()])
    prov = df[["model", "prompt_sha"]].drop_duplicates()
    if len(prov) != 1:
        raise ValueError(f"labels come from more than one model/prompt:\n{prov}")
    return df


def main(argv=None):
    tag, name = (argv or sys.argv[1:])[:2]
    from huggingface_hub import HfApi, hf_hub_download
    files = sorted(label_files(HfApi().list_repo_files(REPO, repo_type="dataset"), tag), key=len)  # main first
    groups = []
    for f in files:
        path = hf_hub_download(REPO, f, repo_type="dataset", force_download=True)
        groups.append([json.loads(line) for line in open(path, encoding="utf-8") if line.strip()])
        print(f"{f}: {len(groups[-1]):,}")
    df = merge_records(groups)
    sample = pd.read_parquet(PROCESSED / "cfpb_label_sample.parquet")
    sample["id"] = sample["id"].astype(str)
    df = df.merge(sample[["id", "issue", "gold", "narrative_words"]], on="id", how="inner")
    missing = sorted(set(sample["id"]) - set(df["id"]))
    out = PROCESSED / f"hardship_labels_{name}.parquet"
    df.to_parquet(out, index=False)
    print(f"{len(df):,} labels ({df['gold'].sum()} gold) -> {out}\nnot labelled: {missing}")


if __name__ == "__main__":
    main()
