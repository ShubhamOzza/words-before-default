"""Score fine-tuned students (wbd.models.finetune) on the 200 gold complaints and time them on CPU.

Same metrics as distill.py, so the table compares: 14B teacher | TF-IDF/embedding student | transformer
student(s). Gold complaints were never trained on; reference = Claude labels (validated vs human).

Usage:  python -m wbd.models.student_eval distilroberta-base [roberta-base ...]
        python -m wbd.models.student_eval --dir PATH_TO_LOCAL_STUDENT_PARENT name   (no download)
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, f1_score

from wbd.config import MODELS, PROCESSED
from wbd.labeling import agreement
from wbd.models import distill as D
from wbd.models import finetune as FT

LOCAL = MODELS / "students"


def fetch(name: str) -> Path:
    from huggingface_hub import snapshot_download
    snapshot_download(FT.REPO, repo_type="dataset", local_dir=LOCAL,
                      allow_patterns=[f"private/students/{name}/*", f"private/students/{name}_preds.parquet"])
    return LOCAL / "private" / "students"


def single(ref_y, pred, teach) -> dict:
    return {"acc": round(float((pred == ref_y).mean()), 3), "kappa": round(float(cohen_kappa_score(ref_y, pred)), 3),
            "kappa_ci95": D.boot_kappa(ref_y, pred),
            "macro_f1": round(float(f1_score(ref_y, pred, average="macro", zero_division=0)), 3),
            "minus_teacher_kappa_ci95": D.boot_kappa(ref_y, pred, teach),
            "vs_teacher_kappa": round(float(cohen_kappa_score(teach, pred)), 3)}


def score(preds: pd.DataFrame, meta: dict, ref: pd.DataFrame) -> dict:
    lab = pd.read_parquet(D.LABELS_FILE).set_index("id")
    g = preds[preds["split"] == "gold"]
    g = g[g["id"].isin(ref.index)].reset_index(drop=True)
    r, t = ref.loc[g["id"]], lab.loc[g["id"]]
    res = {}
    for f, classes in meta["fields"].items():
        P = np.vstack(g[f"p_{f}"])
        res[f] = single(r[f].to_numpy(), np.array(classes)[P.argmax(1)], t[f].to_numpy())
        if f == "hardship_type":   # group = sum of the type probabilities in each group
            groups = np.array([D.hardship_group(c) for c in classes])
            names = np.array(["hardship", "contests", "none"])
            G = np.stack([P[:, groups == n].sum(1) for n in names], 1)
            gp = names[G.argmax(1)]
            ref_g, teach_g = r[f].map(D.hardship_group).to_numpy(), t[f].map(D.hardship_group).to_numpy()
            res["hardship_group"] = single(ref_g, gp, teach_g)
            conf = G.max(1)
            res["hardship_group"]["by_confidence"] = {
                f"top_{int(c * 100)}pct": round(float((gp == ref_g)[conf >= np.quantile(conf, 1 - c)].mean()), 3)
                for c in (1.0, 0.8, 0.6)}
    RF = np.vstack(g["p_reg_f"]) >= np.array(meta["reg_f_thresholds"])
    keep5 = lambda xs: [x for x in list(xs) if x in meta["reg_f"]]  # noqa: E731
    stud = pd.Series([[l for l, on in zip(meta["reg_f"], row) if on] for row in RF], index=g["id"])
    ref_sets = r["reg_f_concern"].apply(keep5)
    res["reg_f_5"] = agreement._list_scores(ref_sets, stud.loc[ref_sets.index], meta["reg_f"])
    res["reg_f_any_f1"] = round(float(f1_score(ref_sets.apply(bool), stud.loc[ref_sets.index].apply(bool))), 3)
    return res


def cpu_speed(model_dir: Path, texts: list[str]) -> dict:
    import torch
    torch.set_num_threads(max(1, torch.get_num_threads()))
    m, tok, meta = FT.load_student(model_dir)
    FT.predict(m, tok, texts[:8], meta["max_len"])                      # warm-up
    t0 = time.time()
    FT.predict(m, tok, texts, meta["max_len"], batch=16)
    batch_ms = (time.time() - t0) / len(texts) * 1000
    t0 = time.time()
    for x in texts[:30]:
        FT.predict(m, tok, [x], meta["max_len"], batch=1)
    return {"cpu_ms_per_complaint_batched": round(batch_ms, 1),
            "cpu_ms_single_complaint": round((time.time() - t0) / 30 * 1000, 1)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+")
    ap.add_argument("--dir", help="local folder holding <name>/ and <name>_preds.parquet (skips download)")
    a = ap.parse_args(argv)
    ref = agreement.load(D.REF_FILE)
    s = pd.read_parquet(PROCESSED / "cfpb_label_sample.parquet")
    s["id"] = s["id"].astype(str)
    gold_texts = s.loc[s["gold"], "text"].tolist()
    old = json.loads((D.REPORTS / "distill_results.json").read_text())
    rows, out = [], {}
    for name in a.names:
        base = Path(a.dir) if a.dir else fetch(name)
        meta = json.loads((base / name / "meta.json").read_text())
        res = score(pd.read_parquet(base / f"{name}_preds.parquet"), meta, ref)
        res["speed"] = cpu_speed(base / name, gold_texts)
        res["meta"] = {k: meta[k] for k in ("base_model", "best", "reg_f_thresholds", "max_len", "n_train", "n_val")}
        out[name] = res
        print(f"{name}: best epoch {meta['best']['epoch']} | CPU {res['speed']}")
    fields = ["hardship_group", "hardship_type", "ability_to_pay", "intent_to_pay", "requested_remedy", "distress"]
    for f in fields:
        row = {"field": f, "teacher κ": old[f]["teacher_vs_ref"]["kappa"], "tfidf student κ": old[f]["student_vs_ref"]["kappa"]}
        for name in a.names:
            row[f"{name} κ"] = out[name][f]["kappa"]
            row[f"{name} − teacher CI"] = str(out[name][f]["minus_teacher_kappa_ci95"])
        rows.append(row)
    rows.append({"field": "reg_f any (F1)", "teacher κ": old["reg_f_any"]["teacher_vs_ref_f1"],
                 "tfidf student κ": old["reg_f_any"]["student_vs_ref_f1"],
                 **{f"{n} κ": out[n]["reg_f_any_f1"] for n in a.names}})
    rows.append({"field": "reg_f 5 concerns (F1)", "teacher κ": old["reg_f_5"]["teacher_vs_ref"]["f1"],
                 "tfidf student κ": old["reg_f_5"]["student_vs_ref"]["f1"],
                 **{f"{n} κ": out[n]["reg_f_5"]["f1"] for n in a.names}})
    pd.set_option("display.width", 220)
    print(pd.DataFrame(rows).to_string(index=False))
    for n in a.names:
        print(n, "hardship_group by confidence:", out[n]["hardship_group"]["by_confidence"])
    if not a.dir:
        (D.REPORTS / "student_transformer_results.json").write_text(json.dumps(out, indent=2))
        print("saved reports/student_transformer_results.json")


if __name__ == "__main__":
    main()
