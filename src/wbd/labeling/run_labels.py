"""Resumable hardship-labelling run on ONE GPU (one shard of the sample).

Used by the Kaggle notebook (notebooks/04c_kaggle_labels.ipynb), which starts one copy per GPU:
    CUDA_VISIBLE_DEVICES=0 python run_labels.py --shard 0 2
    CUDA_VISIBLE_DEVICES=1 python run_labels.py --shard 1 2

Same model, prompt, 4-bit setup and GPU type (T4) as the run validated on the gold set.
Each shard saves its own file private/labels/<tag>_s<k>of<n>.jsonl on the private HF dataset
(so two processes never overwrite each other) and skips anything already labelled in ANY file
of the same tag, so runs can be stopped, resumed, or re-split freely.
"""
from __future__ import annotations

import argparse
import json
import os
import time

try:                                    # package layout (local)
    from wbd.features import hardship_schema as hs
    from wbd.labeling import local_llm as L
except ImportError:                     # flat files written by the notebook
    import hardship_schema as hs
    import local_llm as L


def tag_for(model_id: str) -> str:
    return f"{model_id.split('/')[-1].lower()}_{hs.PROMPT_VERSION}"


def label_files(repo_files: list[str], tag: str) -> list[str]:
    """All label files of this tag: the main file and every shard file (but not other versions)."""
    base = f"private/labels/{tag}"
    return [f for f in repo_files if f == base + ".jsonl" or (f.startswith(base + "_s") and f.endswith(".jsonl"))]


def shard_path(tag: str, k: int, n: int) -> str:
    return f"private/labels/{tag}.jsonl" if n == 1 else f"private/labels/{tag}_s{k}of{n}.jsonl"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen2.5-14B-Instruct")
    p.add_argument("--shard", nargs=2, type=int, default=[0, 1], metavar=("K", "N"))
    p.add_argument("--hours", type=float, default=11.3, help="stop cleanly before the session limit")
    p.add_argument("--repo", default="ShubhamOza/words-before-default")
    p.add_argument("--gold-only", action="store_true")
    a = p.parse_args(argv)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    import pandas as pd
    import torch
    from huggingface_hub import HfApi, hf_hub_download

    t_start = time.time()
    k, n = a.shard
    api = HfApi()
    assert api.repo_info(a.repo, repo_type="dataset").private, "repo must be private"
    sample = pd.read_parquet(hf_hub_download(a.repo, "private/cfpb_label_sample.parquet", repo_type="dataset"))
    sample["id"] = sample["id"].astype(str)

    tag = tag_for(a.model)
    out_path = shard_path(tag, k, n)
    done, skip = {}, set()
    for f in label_files(api.list_repo_files(a.repo, repo_type="dataset"), tag):
        recs = {r["id"]: r for r in map(json.loads, open(hf_hub_download(
            a.repo, f, repo_type="dataset", force_download=True), encoding="utf-8")) if r}
        skip |= set(recs)
        if f == out_path:
            done = recs
    log(f"shard {k}/{n} -> {out_path} | own file {len(done):,} | skipping {len(skip):,} already labelled")

    def save():
        body = "".join(json.dumps(r) + "\n" for r in done.values()).encode("utf-8")
        for attempt in range(5):        # two shards commit to the same repo: retry on a clash
            try:
                api.upload_file(path_or_fileobj=body, path_in_repo=out_path, repo_id=a.repo, repo_type="dataset",
                                commit_message=f"{tag} shard {k}/{n}: {len(done)} labels")
                return
            except Exception as e:      # noqa: BLE001 - keep labelling; the next save includes everything
                log(f"save failed ({type(e).__name__}), retry {attempt + 1}/5")
                time.sleep(15 * (attempt + 1))

    batch, save_every = (4, 5) if "14B" in a.model else (16, 10)
    todo = L.plan_order(sample, skip, a.gold_only, block=batch * save_every, shard=(k, n))
    batches = [todo.iloc[i:i + batch] for i in range(0, len(todo), batch)]
    log(f"{len(todo):,} to label in {len(batches)} batches")
    if not batches:
        return

    log(f"loading {a.model} | prompt {hs.PROMPT_VERSION} {hs.PROMPT_SHA}")
    model, tok = L.load(a.model)
    log(f"model loaded, GPU memory {torch.cuda.memory_allocated() / 1e9:.1f} GB")

    def keep(recs):
        for r in recs:
            r.update(model=a.model, prompt_version=hs.PROMPT_VERSION, prompt_sha=hs.PROMPT_SHA)
            done[r["id"]] = r

    failed_all, t0, deadline = [], time.time(), t_start + a.hours * 3600
    try:
        for j, b in enumerate(batches, 1):
            if time.time() > deadline:
                log("time limit reached - stopping cleanly (re-run to continue)")
                break
            recs, failed = L.label_batch_safe(model, tok, list(zip(b["id"], b["text"])))
            keep(recs)
            failed_all += failed
            if j % save_every == 0 or j == len(batches):
                save()
                el = (time.time() - t0) / 60
                log(f"{j}/{len(batches)} batches | this file {len(done):,} | failed {len(failed_all)} | "
                    f"{el:.0f} min | ~{el / j * (len(batches) - j):.0f} min left")
        if failed_all and time.time() < deadline:
            log(f"retrying {len(failed_all)} unparsed answers one at a time")
            rows = sample.set_index("id").loc[failed_all]
            for cid, text in zip(rows.index, rows["text"]):
                recs, _ = L.label_batch_safe(model, tok, [(cid, text)], max_new_tokens=512)
                keep(recs)
    finally:
        save()
        log(f"saved {len(done):,} labels to {out_path} - DONE")


if __name__ == "__main__":
    main()
