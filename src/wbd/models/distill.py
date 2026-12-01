"""Step 4c: distil the 14B LLM hardship labels into cheap CPU classifiers ("students").

Why: the 14B teacher needs a GPU and ~25 s per complaint; a collections system has to score every
note as it arrives, on ordinary servers, with no text leaving the building. If a small model trained
on the teacher's labels gets close to the teacher, the GPU is only needed to make training labels.

Data:   train = 3,799 non-gold complaints with 14B v3 labels (data/processed/hardship_labels_qwen14b.parquet)
        test  = the 200 gold complaints, never used for training or tuning.
Truth:  Claude's reference labels (data/gold/labels_claude.jsonl, validated against a human on 45).
Models: TF-IDF + logistic regression; bge-small sentence embeddings + logistic regression; their average.
        Settings (C, class weights, which model) are chosen by 5-fold CV against the teacher on the
        training set only. The gold set is used once, for the final report.
Not distilled: reg_f "false_or_misleading" (teacher over-tags it: 78 vs 23 on gold) and vulnerability
        (too rare to learn: 9 reference cases in 200); these stay with rules + human review.

Usage:  python -m wbd.models.distill
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from wbd.config import DATA, MODELS, PROCESSED, ROOT, SEED
from wbd.features import hardship_schema as hs
from wbd.labeling import agreement

EMB_MODEL = "BAAI/bge-small-en-v1.5"
LABELS_FILE = PROCESSED / "hardship_labels_qwen14b.parquet"
REF_FILE = DATA / "gold" / "labels_claude.jsonl"
OUT_DIR = MODELS / "distilled"
REPORTS = ROOT / "reports"

CONTESTS = {"dispute", "fraud_claim", "servicing_error"}
SINGLE_TASKS = ["hardship_group", "hardship_type", "ability_to_pay", "intent_to_pay", "requested_remedy", "distress"]
REG_F_USED = [l for l in hs.REG_F if l != "false_or_misleading"]
GRID = {"tfidf": [0.5, 2.0, 8.0], "emb": [0.25, 1.0, 4.0]}


def hardship_group(t: str) -> str:
    """What a collector acts on: a real hardship, contesting the debt, or neither."""
    return "none" if t == "none" else "contests" if t in CONTESTS else "hardship"


def tfidf() -> TfidfVectorizer:
    return TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.9, sublinear_tf=True, max_features=50_000,
                           strip_accents="unicode")


@lru_cache(maxsize=1)
def encoder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(EMB_MODEL, device="cpu")


def embed(texts: list[str], ids: list[str] | None = None) -> np.ndarray:
    """bge-small embeddings on CPU; cached by id for the 4,000-complaint sample."""
    cache = PROCESSED / "embeddings" / "bge_small_cfpb.parquet"
    if ids is not None and cache.exists():
        c = pd.read_parquet(cache).set_index("id")
        if set(ids) <= set(c.index):
            return np.vstack(c.loc[ids, "e"].to_numpy()).astype(np.float32)
    e = encoder().encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=ids is not None)
    if ids is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"id": ids, "e": list(e.astype(np.float32))}).to_parquet(cache, index=False)
    return e.astype(np.float32)


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    lab = pd.read_parquet(LABELS_FILE)
    s = pd.read_parquet(PROCESSED / "cfpb_label_sample.parquet")
    s["id"] = s["id"].astype(str)
    df = lab.merge(s[["id", "text"]], on="id").sort_values("id").reset_index(drop=True)
    df["hardship_group"] = df["hardship_type"].map(hardship_group)
    for l in REG_F_USED:
        df[f"rf_{l}"] = df["reg_f_concern"].apply(lambda xs, l=l: int(l in list(xs)))
    ref = agreement.load(REF_FILE)
    ref["hardship_group"] = ref["hardship_type"].map(hardship_group)
    return df, ref


def _cv_proba(X, y, C, cw, cv):
    lr = LogisticRegression(C=C, class_weight=cw, max_iter=3000)
    return cross_val_predict(lr, X, y, cv=cv, method="predict_proba", n_jobs=-1)


def select(Xs: dict, y: np.ndarray, binary: bool) -> dict:
    """Pick feature set / C / class weights by 5-fold CV agreement with the teacher (train set only)."""
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    classes = np.unique(y)
    score = (lambda yy, p: f1_score(yy, p, zero_division=0)) if binary else cohen_kappa_score
    best, oof = {}, {}
    for name, X in Xs.items():
        for C in GRID[name]:
            for cw in (None, "balanced"):
                P = _cv_proba(X, y, C, cw, cv)
                s = score(y, classes[P.argmax(1)])
                if s > best.get(name, (-1,))[0]:
                    best[name], oof[name] = (s, C, cw), P
    ens = score(y, classes[((oof["tfidf"] + oof["emb"]) / 2).argmax(1)])
    cands = {"tfidf": best["tfidf"][0], "emb": best["emb"][0], "ensemble": ens}
    kind = max(cands, key=cands.get)
    return {"kind": kind, "cv": round(cands[kind], 3), "cv_all": {k: round(v, 3) for k, v in cands.items()},
            "tfidf": best["tfidf"][1:], "emb": best["emb"][1:]}


def fit(Xs: dict, y: np.ndarray, choice: dict) -> dict:
    parts = ["tfidf", "emb"] if choice["kind"] == "ensemble" else [choice["kind"]]
    return {p: LogisticRegression(C=choice[p][0], class_weight=choice[p][1], max_iter=3000).fit(Xs[p], y)
            for p in parts}


def proba(models: dict, Xs: dict) -> tuple[np.ndarray, np.ndarray]:
    P = np.mean([m.predict_proba(Xs[p]) for p, m in models.items()], axis=0)
    return next(iter(models.values())).classes_, P


def boot_kappa(ref, a, b=None, n=1000, seed=SEED):
    """95% CI of kappa(ref, a), and of kappa(ref, a) - kappa(ref, b) when b is given."""
    rng = np.random.default_rng(seed)
    ref, a = np.asarray(ref), np.asarray(a)
    b = None if b is None else np.asarray(b)
    out = []
    for _ in range(n):
        i = rng.integers(0, len(ref), len(ref))
        ka = cohen_kappa_score(ref[i], a[i])
        out.append(ka - cohen_kappa_score(ref[i], b[i]) if b is not None else ka)
    out = np.nan_to_num(out)
    return [round(float(np.percentile(out, 2.5)), 3), round(float(np.percentile(out, 97.5)), 3)]


def main() -> None:
    t_all = time.time()
    df, ref = load()
    train, gold = df[~df["gold"]].reset_index(drop=True), df[df["gold"]].reset_index(drop=True)
    gold = gold[gold["id"].isin(ref.index)].reset_index(drop=True)
    r = ref.loc[gold["id"]]
    print(f"train {len(train):,} (teacher labels) | test {len(gold)} gold (reference labels)")

    vec = tfidf().fit(train["text"])
    E = embed(df["text"].tolist(), df["id"].tolist())
    e_by_id = dict(zip(df["id"], E))
    Xtr = {"tfidf": vec.transform(train["text"]), "emb": np.vstack([e_by_id[i] for i in train["id"]])}
    Xte = {"tfidf": vec.transform(gold["text"]), "emb": np.vstack([e_by_id[i] for i in gold["id"]])}

    results, bundle = {}, {"vectorizer": vec, "emb_model": EMB_MODEL, "tasks": {}}
    for task in SINGLE_TASKS:
        y = train[task].to_numpy()
        ch = select(Xtr, y, binary=False)
        models = fit(Xtr, y, ch)
        classes, P = proba(models, Xte)
        pred = classes[P.argmax(1)]
        ref_y, teach = r[task].to_numpy(), gold[task].to_numpy()
        major = pd.Series(y).mode()[0]
        res = {"chosen": ch["kind"], "cv_kappa_vs_teacher": ch["cv_all"],
               "student_vs_ref": {"acc": round(float((pred == ref_y).mean()), 3),
                                  "kappa": round(float(cohen_kappa_score(ref_y, pred)), 3),
                                  "kappa_ci95": boot_kappa(ref_y, pred),
                                  "macro_f1": round(float(f1_score(ref_y, pred, average="macro", zero_division=0)), 3)},
               "teacher_vs_ref": {"acc": round(float((teach == ref_y).mean()), 3),
                                  "kappa": round(float(cohen_kappa_score(ref_y, teach)), 3),
                                  "kappa_ci95": boot_kappa(ref_y, teach),
                                  "macro_f1": round(float(f1_score(ref_y, teach, average="macro", zero_division=0)), 3)},
               "student_minus_teacher_kappa_ci95": boot_kappa(ref_y, pred, teach),
               "student_vs_teacher": {"acc": round(float((pred == teach).mean()), 3),
                                      "kappa": round(float(cohen_kappa_score(teach, pred)), 3)},
               "majority_baseline_acc": round(float((ref_y == major).mean()), 3)}
        if task == "hardship_group":     # human-in-the-loop view: accuracy when only confident cases are automated
            conf = P.max(1)
            res["by_confidence"] = {}
            for cover in (1.0, 0.8, 0.6):
                keep = conf >= np.quantile(conf, 1 - cover)
                res["by_confidence"][f"top_{int(cover * 100)}pct"] = round(float((pred[keep] == ref_y[keep]).mean()), 3)
        results[task] = res
        bundle["tasks"][task] = {"models": models, "choice": ch}
        print(f"{task:17s} {ch['kind']:8s} student κ {res['student_vs_ref']['kappa']:.2f} "
              f"{res['student_vs_ref']['kappa_ci95']} | teacher κ {res['teacher_vs_ref']['kappa']:.2f} | "
              f"diff CI {res['student_minus_teacher_kappa_ci95']}")

    # Reg F: one binary classifier per concern; scored as a set like agreement.py, on the 5 concerns used
    stud_sets, rf_res = {i: [] for i in gold["id"]}, {}
    for l in REG_F_USED:
        y = train[f"rf_{l}"].to_numpy()
        ch = select(Xtr, y, binary=True)
        models = fit(Xtr, y, ch)
        classes, P = proba(models, Xte)
        for i, p in zip(gold["id"], classes[P.argmax(1)]):
            if p == 1:
                stud_sets[i].append(l)
        bundle["tasks"][f"rf_{l}"] = {"models": models, "choice": ch}
        rf_res[l] = {"chosen": ch["kind"], "cv_f1_vs_teacher": ch["cv"]}
    keep5 = lambda xs: [x for x in list(xs) if x in REG_F_USED]  # noqa: E731
    ref_sets = r["reg_f_concern"].apply(keep5)
    teach_sets = gold.set_index("id")["reg_f_concern"].apply(keep5)
    stud = pd.Series(stud_sets).loc[ref_sets.index]
    results["reg_f_5"] = {"per_concern_choice": rf_res,
                          "student_vs_ref": agreement._list_scores(ref_sets, stud, REG_F_USED),
                          "teacher_vs_ref": agreement._list_scores(ref_sets, teach_sets.loc[ref_sets.index], REG_F_USED)}
    any_ref, any_st = ref_sets.apply(bool).to_numpy(), stud.apply(bool).to_numpy()
    any_te = teach_sets.loc[ref_sets.index].apply(bool).to_numpy()
    results["reg_f_any"] = {"student_vs_ref_f1": round(float(f1_score(any_ref, any_st)), 3),
                            "teacher_vs_ref_f1": round(float(f1_score(any_ref, any_te)), 3),
                            "ref_positive": int(any_ref.sum())}
    print(f"reg_f (5 concerns) student F1 {results['reg_f_5']['student_vs_ref']['f1']} | "
          f"teacher F1 {results['reg_f_5']['teacher_vs_ref']['f1']} | any-concern F1 student "
          f"{results['reg_f_any']['student_vs_ref_f1']} teacher {results['reg_f_any']['teacher_vs_ref_f1']}")

    # speed: the whole student on the 200 gold texts, CPU (one-off embedding-model load excluded)
    encoder()
    t0 = time.time()
    Xs = {"tfidf": vec.transform(gold["text"]), "emb": embed(gold["text"].tolist())}
    for t in bundle["tasks"].values():
        proba(t["models"], Xs)
    ms = (time.time() - t0) / len(gold) * 1000
    results["speed"] = {"cpu_ms_per_complaint": round(ms, 1), "teacher_gpu_s_per_complaint": 25}
    print(f"student speed: {ms:.0f} ms per complaint on this laptop CPU (teacher ~25 s on a T4 GPU)")

    meta = {"teacher": "Qwen/Qwen2.5-14B-Instruct", "prompt_version": hs.PROMPT_VERSION,
            "prompt_sha": str(df["prompt_sha"].iloc[0]), "n_train": len(train), "n_test": len(gold),
            "reference": "Claude reference labels, validated vs human on 45 (hardship kappa 0.69)",
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    bundle["meta"] = meta
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, OUT_DIR / "hardship_student.joblib")
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "distill_results.json").write_text(json.dumps({"meta": meta, **results}, indent=2))
    print(f"saved {OUT_DIR / 'hardship_student.joblib'} and reports/distill_results.json "
          f"({(time.time() - t_all) / 60:.1f} min)")


if __name__ == "__main__":
    main()
