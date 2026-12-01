"""Hardship labelling with a self-hosted open-weights model (Hugging Face transformers).

Why self-hosted: no borrower text leaves the environment (the production design),
greedy decoding makes labels reproducible, and there is no API quota or per-call cost.
Uses exactly the same prompt and schema as the Gemini pilot (hardship_schema.PROMPT),
one complaint per prompt, many prompts per GPU batch.
"""
from __future__ import annotations

try:                                    # package layout (local)
    from wbd.features import hardship_schema as hs
except ImportError:                     # flat files written by the Colab notebook
    import hardship_schema as hs

SYSTEM = "You are a careful data labeller for a lender's collections team. Reply with JSON only."


def load(model_id: str, four_bit: bool | None = None):
    """Load tokenizer + model. On a GPU defaults to 4-bit NF4 so a 7B model fits a 16 GB T4."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = "left"           # decoder-only batching must pad on the left
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    kw = {}
    if torch.cuda.is_available():
        if four_bit is None or four_bit:
            from transformers import BitsAndBytesConfig
            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
        else:
            kw["dtype"] = torch.float16
        kw["device_map"] = "auto"
    model = AutoModelForCausalLM.from_pretrained(model_id, **kw).eval()
    return model, tok


def chat_prompt(tok, cid: str, text: str, max_words: int = 400) -> str:
    msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": hs.build_batch_prompt([(cid, text)], max_words=max_words)}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def generate(model, tok, prompts: list[str], max_new_tokens: int = 320) -> list[str]:
    import torch
    enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    with torch.inference_mode():
        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                             temperature=None, top_p=None, top_k=None, pad_token_id=tok.pad_token_id)
    return tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)


def plan_order(df, skip_ids, gold_only: bool, block: int, shard: tuple[int, int] = (0, 1), seed: int = 42):
    """Rows of `df` (columns id, gold, narrative_words) still to label, in run order.

    Gold first, shortest first. The rest in a seeded random order, so a run stopped early still
    leaves a random sample rather than just the shortest complaints; inside each block of `block`
    rows they are sorted by length so a GPU batch wastes less padding. The order is fixed on the
    full non-gold set before anything is skipped, so resuming never reshuffles.
    shard=(k, n) splits the non-gold rows across n workers (gold must already be done when n > 1).
    """
    import numpy as np
    import pandas as pd
    k, n = shard
    gold = df[df["gold"] & ~df["id"].isin(skip_ids)].sort_values("narrative_words")
    if gold_only:
        return gold
    rest = df[~df["gold"]].sample(frac=1, random_state=seed).iloc[k::n]
    rest = rest.assign(_blk=np.arange(len(rest)) // block)
    rest = rest[~rest["id"].isin(skip_ids)].sort_values(["_blk", "narrative_words"]).drop(columns="_blk")
    if n > 1:
        if len(gold):
            raise ValueError("label the gold set with SHARD = (0, 1) before splitting the run")
        return rest
    return pd.concat([gold, rest])


def label_batch_safe(model, tok, items: list[tuple[str, str]], max_new_tokens: int = 320):
    """label_batch, but on GPU out-of-memory free the cache and retry in halves (down to one item)."""
    import torch
    try:
        return label_batch(model, tok, items, max_new_tokens)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        if len(items) == 1:
            return [], [str(items[0][0])]
        h = len(items) // 2
        a = label_batch_safe(model, tok, items[:h], max_new_tokens)
        b = label_batch_safe(model, tok, items[h:], max_new_tokens)
        return a[0] + b[0], a[1] + b[1]


def label_batch(model, tok, items: list[tuple[str, str]], max_new_tokens: int = 320):
    """items = [(id, text)] -> (records, failed_ids). Our id is kept, not the model's copy of it."""
    raws = generate(model, tok, [chat_prompt(tok, cid, text) for cid, text in items], max_new_tokens)
    recs, failed = [], []
    for (cid, _), raw in zip(items, raws):
        try:
            r = hs.parse_response(raw)[0]
            r["id"] = str(cid)
            recs.append(r)
        except Exception:
            failed.append(str(cid))
    return recs, failed
