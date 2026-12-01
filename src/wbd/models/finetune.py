"""Step 4d: fine-tune a small transformer on the 14B teacher's labels (multi-task), on a Kaggle/Colab GPU.

One shared encoder reads the complaint once; a small linear head per field predicts every label
(hardship type, ability, intent, remedy, distress) plus 5 Reg F concerns (multi-label). One forward
pass gives all labels, so CPU serving stays cheap.

Data split (same as the TF-IDF students in distill.py):
  - the 200 gold complaints are NEVER trained on or used for choices; they are only predicted, and
    scored locally against the reference labels (wbd.models.student_eval);
  - the other 3,799 are split 90/10 into train / validation; the epoch and the Reg F thresholds are
    chosen on validation agreement with the teacher.

Usage (GPU):  python finetune.py --model distilroberta-base
Outputs to the private HF dataset: private/students/<name>/ (encoder, tokenizer, heads.pt, meta.json)
and private/students/<name>_preds.parquet (probabilities for all 4,000 complaints).
"""
from __future__ import annotations

import argparse
import copy
import json
import time

import numpy as np

try:
    from wbd.features import hardship_schema as hs
except ImportError:
    import hardship_schema as hs

REPO = "ShubhamOza/words-before-default"
FIELDS = {"hardship_type": hs.HARDSHIP_TYPES, "ability_to_pay": hs.ABILITY, "intent_to_pay": hs.INTENT,
          "requested_remedy": hs.REMEDY, "distress": ["low", "medium", "high"]}
REG_F_USED = [l for l in hs.REG_F if l != "false_or_misleading"]   # teacher over-tags it; not learned


def encode_labels(df) -> tuple[dict, np.ndarray]:
    """Label strings -> class indices per field, and a 0/1 matrix for the Reg F concerns."""
    y = {f: np.array([vals.index(v) for v in df[f]], dtype=np.int64) for f, vals in FIELDS.items()}
    rf = np.array([[float(l in list(xs)) for l in REG_F_USED] for xs in df["reg_f_concern"]], dtype=np.float32)
    return y, rf


def build_model(encoder, dropout: float = 0.1):
    import torch
    from torch import nn

    class MultiTask(nn.Module):
        def __init__(self):
            super().__init__()
            h = encoder.config.hidden_size
            self.encoder, self.drop = encoder, nn.Dropout(dropout)
            self.heads = nn.ModuleDict({f: nn.Linear(h, len(v)) for f, v in FIELDS.items()})
            self.rf = nn.Linear(h, len(REG_F_USED))

        def forward(self, input_ids, attention_mask):
            x = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            m = attention_mask.unsqueeze(-1).to(x.dtype)
            pooled = self.drop((x * m).sum(1) / m.sum(1).clamp(min=1))      # mean over real tokens
            return {f: h(pooled) for f, h in self.heads.items()}, self.rf(pooled)

    return MultiTask()


def loss_fn(out, rf_logits, y: dict, y_rf):
    from torch.nn import functional as F
    loss = sum(F.cross_entropy(out[f], y[f]) for f in FIELDS)
    return loss + F.binary_cross_entropy_with_logits(rf_logits, y_rf)


def save_student(model, tok, path, meta: dict):
    import torch
    from pathlib import Path
    path = Path(path)
    model.encoder.save_pretrained(path / "encoder")
    tok.save_pretrained(path / "encoder")
    torch.save({k: v for k, v in model.state_dict().items() if not k.startswith("encoder.")}, path / "heads.pt")
    (path / "meta.json").write_text(json.dumps(meta, indent=2))


def load_student(path, device="cpu"):
    """-> (model, tokenizer, meta). Used locally for CPU scoring and later by the API."""
    import torch
    from pathlib import Path
    from transformers import AutoModel, AutoTokenizer
    path = Path(path)
    tok = AutoTokenizer.from_pretrained(path / "encoder")
    model = build_model(AutoModel.from_pretrained(path / "encoder"))
    model.load_state_dict(torch.load(path / "heads.pt", map_location=device), strict=False)
    return model.to(device).eval(), tok, json.loads((path / "meta.json").read_text())


def predict(model, tok, texts, max_len: int, batch: int = 32, device="cpu"):
    """-> ({field: probs [n, k]}, reg_f probs [n, 5]). Sorted by length internally for speed."""
    import torch
    order = np.argsort([len(t) for t in texts])
    probs = {f: np.zeros((len(texts), len(v)), np.float32) for f, v in FIELDS.items()}
    rf = np.zeros((len(texts), len(REG_F_USED)), np.float32)
    with torch.inference_mode():
        for i in range(0, len(texts), batch):
            idx = order[i:i + batch]
            enc = tok([texts[j] for j in idx], truncation=True, max_length=max_len, padding=True,
                      return_tensors="pt").to(device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
                out, r = model(enc["input_ids"], enc["attention_mask"])
            for f in FIELDS:
                probs[f][idx] = out[f].float().softmax(-1).cpu().numpy()
            rf[idx] = r.float().sigmoid().cpu().numpy()
    return probs, rf


def val_score(probs, rf, y, y_rf, thr=0.5) -> dict:
    from sklearn.metrics import cohen_kappa_score, f1_score
    s = {f: cohen_kappa_score(y[f], probs[f].argmax(1)) for f in FIELDS}
    s["reg_f_f1"] = f1_score(y_rf, rf >= thr, average="micro", zero_division=0)
    s["mean"] = float(np.mean(list(s.values())))
    return {k: round(float(v), 4) for k, v in s.items()}


def tune_thresholds(rf, y_rf) -> list[float]:
    """Per-concern probability cut-off with the best F1 against the teacher on validation."""
    from sklearn.metrics import f1_score
    grid = np.arange(0.15, 0.80, 0.05)
    return [round(float(grid[int(np.argmax([f1_score(y_rf[:, j], rf[:, j] >= t, zero_division=0) for t in grid]))]), 2)
            for j in range(y_rf.shape[1])]


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="distilroberta-base")
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--max-len", type=int, default=384)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-upload", action="store_true")
    a = p.parse_args(argv)

    import pandas as pd
    import torch
    from huggingface_hub import HfApi, hf_hub_download
    from sklearn.model_selection import train_test_split
    from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    api = HfApi()
    assert api.repo_info(REPO, repo_type="dataset").private, "repo must be private"
    lab = pd.read_parquet(hf_hub_download(REPO, "private/labels/hardship_labels_qwen14b.parquet", repo_type="dataset"))
    s = pd.read_parquet(hf_hub_download(REPO, "private/cfpb_label_sample.parquet", repo_type="dataset"))
    s["id"] = s["id"].astype(str)
    df = lab.drop(columns=["gold"], errors="ignore").merge(s[["id", "text", "gold"]], on="id")
    df = df.sort_values("id").reset_index(drop=True)
    pool = df[~df["gold"]]
    tr_ids, va_ids = train_test_split(pool["id"], test_size=0.1, random_state=a.seed, stratify=pool["hardship_type"]
                                      .where(pool["hardship_type"].map(pool["hardship_type"].value_counts()) >= 10, "rare"))
    df["split"] = np.where(df["gold"], "gold", np.where(df["id"].isin(set(va_ids)), "val", "train"))
    tr, va = df[df["split"] == "train"], df[df["split"] == "val"]
    print(f"{a.model} on {dev}: train {len(tr)} | val {len(va)} | gold (predict only) {int(df['gold'].sum())}", flush=True)

    tok = AutoTokenizer.from_pretrained(a.model)
    model = build_model(AutoModel.from_pretrained(a.model)).to(dev)
    ytr, rftr = encode_labels(tr)
    yva, rfva = encode_labels(va)
    enc = tok(tr["text"].tolist(), truncation=True, max_length=a.max_len)

    def batches(rng):
        idx = rng.permutation(len(tr))
        for i in range(0, len(idx), a.batch):
            b = idx[i:i + a.batch]
            pad = tok.pad({"input_ids": [enc["input_ids"][j] for j in b],
                           "attention_mask": [enc["attention_mask"][j] for j in b]}, return_tensors="pt")
            yield (pad["input_ids"].to(dev), pad["attention_mask"].to(dev),
                   {f: torch.tensor(ytr[f][b], device=dev) for f in FIELDS}, torch.tensor(rftr[b], device=dev))

    steps = a.epochs * ((len(tr) + a.batch - 1) // a.batch)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    scaler = torch.amp.GradScaler(enabled=dev == "cuda")
    rng = np.random.default_rng(a.seed)
    best, best_state, history = None, None, []
    for ep in range(1, a.epochs + 1):
        model.train()
        t0, total, n = time.time(), 0.0, 0
        for ids, mask, y, yrf in batches(rng):
            with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
                out, r = model(ids, mask)
            loss = loss_fn({f: o.float() for f, o in out.items()}, r.float(), y, yrf)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            total, n = total + loss.item(), n + 1
        model.eval()
        pv, rv = predict(model, tok, va["text"].tolist(), a.max_len, device=dev)
        sc = val_score(pv, rv, yva, rfva)
        history.append({"epoch": ep, "train_loss": round(total / n, 4), **sc})
        print(f"epoch {ep}: loss {total / n:.3f} | val vs teacher {sc} | {time.time() - t0:.0f}s", flush=True)
        if best is None or sc["mean"] > best["mean"]:
            best, best_state = {"epoch": ep, **sc}, copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    pv, rv = predict(model, tok, va["text"].tolist(), a.max_len, device=dev)
    thr = tune_thresholds(rv, rfva)
    probs, rf = predict(model, tok, df["text"].tolist(), a.max_len, device=dev)
    preds = pd.DataFrame({"id": df["id"], "split": df["split"]})
    for f in FIELDS:
        preds[f"p_{f}"] = list(probs[f])
    preds["p_reg_f"] = list(rf)
    name = a.model.split("/")[-1].lower()
    meta = {"base_model": a.model, "fields": FIELDS, "reg_f": REG_F_USED, "reg_f_thresholds": thr,
            "max_len": a.max_len, "best": best, "history": history, "args": vars(a),
            "teacher": "Qwen/Qwen2.5-14B-Instruct", "prompt_sha": str(df["prompt_sha"].iloc[0]),
            "n_train": len(tr), "n_val": len(va)}
    out_dir = f"student_{name}"
    model.cpu()
    save_student(model, tok, out_dir, meta)
    preds.to_parquet(f"{out_dir}_preds.parquet", index=False)
    print(f"best epoch {best['epoch']} | val mean {best['mean']} | reg_f thresholds {thr}", flush=True)
    if not a.no_upload:
        api.upload_folder(folder_path=out_dir, path_in_repo=f"private/students/{name}", repo_id=REPO,
                          repo_type="dataset", commit_message=f"student {name}")
        api.upload_file(path_or_fileobj=f"{out_dir}_preds.parquet", path_in_repo=f"private/students/{name}_preds.parquet",
                        repo_id=REPO, repo_type="dataset", commit_message=f"student {name} predictions")
        print(f"uploaded to private/students/{name} - DONE", flush=True)


if __name__ == "__main__":
    main()
