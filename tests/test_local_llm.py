import numpy as np
import pandas as pd
import pytest
import torch

from wbd.labeling import local_llm as L


def _df(n=400, n_gold=20):
    rng = np.random.default_rng(0)
    return pd.DataFrame({"id": [str(i) for i in range(n)], "gold": [i < n_gold for i in range(n)],
                         "narrative_words": rng.integers(20, 900, n)})


def test_plan_order_gold_first_then_random_not_shortest():
    df = _df()
    order = L.plan_order(df, set(), gold_only=False, block=40)
    assert len(order) == len(df) and order["id"].is_unique
    assert order["gold"].iloc[:20].all() and not order["gold"].iloc[20:].any()
    first = order.iloc[20:220]                         # stop half-way: still a random sample
    assert first["narrative_words"].max() > 800        # not just the shortest complaints
    assert abs(first["narrative_words"].mean() - df["narrative_words"].mean()) < 60


def test_plan_order_resume_keeps_order_and_shards_partition():
    df = _df()
    full = L.plan_order(df, set(), gold_only=False, block=40)
    done = set(full["id"].iloc[:100])
    resumed = L.plan_order(df, done, gold_only=False, block=40)
    assert list(resumed["id"]) == list(full["id"].iloc[100:])  # same order, done ones skipped
    gold_ids = set(df.loc[df["gold"], "id"])
    a = L.plan_order(df, gold_ids, gold_only=False, block=40, shard=(0, 2))
    b = L.plan_order(df, gold_ids, gold_only=False, block=40, shard=(1, 2))
    assert not set(a["id"]) & set(b["id"]) and len(a) + len(b) == len(df) - len(gold_ids)
    with pytest.raises(ValueError):                    # gold must be finished before splitting
        L.plan_order(df, set(), gold_only=False, block=40, shard=(0, 2))


def test_run_labels_file_naming():
    from wbd.labeling import run_labels as R
    tag = R.tag_for("Qwen/Qwen2.5-14B-Instruct")
    assert tag.startswith("qwen2.5-14b-instruct_v")
    files = [f"private/labels/{tag}.jsonl", f"private/labels/{tag}_s0of2.jsonl", f"private/labels/{tag}_s1of2.jsonl",
             "private/labels/qwen2.5-14b-instruct_v2.jsonl", "private/labels/qwen2.5-7b-instruct_v3.jsonl",
             "private/cfpb_label_sample.parquet"]
    assert R.label_files(files, tag) == files[:3]
    assert R.shard_path(tag, 0, 1) == f"private/labels/{tag}.jsonl"
    assert R.shard_path(tag, 1, 2) == f"private/labels/{tag}_s1of2.jsonl"


def test_label_batch_safe_halves_on_oom(monkeypatch):
    sizes = []

    def fake(model, tok, items, max_new_tokens=320):
        sizes.append(len(items))
        if len(items) > 2:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")
        if any(i == "bad" for i, _ in items):           # one item that never fits
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")
        return [{"id": i} for i, _ in items], []

    monkeypatch.setattr(L, "label_batch", fake)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    items = [(str(i), "t") for i in range(5)] + [("bad", "t")]
    recs, failed = L.label_batch_safe(None, None, items)
    assert sorted(r["id"] for r in recs) == [str(i) for i in range(5)]
    assert failed == ["bad"]
    assert sizes[0] == 6
