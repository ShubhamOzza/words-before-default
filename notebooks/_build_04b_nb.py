"""Builds notebooks/04b_open_model_labels_colab.ipynb. Run from the project root."""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
schema_src = (ROOT / "src/wbd/features/hardship_schema.py").read_text(encoding="utf-8")
llm_src = (ROOT / "src/wbd/labeling/local_llm.py").read_text(encoding="utf-8")

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
C = []
C.append(md("""# Words Before Default: hardship labels with a self-hosted open model (Colab T4)

Labels the same 4,000 CFPB narratives with the same prompt and schema as the Gemini pilot
(`src/wbd/features/hardship_schema.py`), but with an **open-weights model running on the Colab GPU**.

**Why not the Gemini free tier:** in our pilot it took ~70 s per complaint and hit the daily request
quota after ~15 requests, so 4,000 complaints would take weeks.

**Why this is also the better design:**
- no complaint text leaves the environment, which is how production would handle real borrower notes;
- greedy decoding with fixed weights makes labels **reproducible**;
- no API quota and no per-call cost.

**Model:** `Qwen/Qwen2.5-7B-Instruct` or `-14B-Instruct` (Apache-2.0), loaded in 4-bit so it fits the 16 GB T4.
Label quality is measured against the 200 hand-labelled gold complaints, not assumed.

**Prompt v2:** the first full run (v1, 7B) over-tagged Reg F concerns (it counted the consumer's own calls),
read ability-to-pay "none" as "not stated", and tagged contacted relatives as elderly borrowers. v2 defines
every value, says what does not count, and adds two worked examples. Workflow: run v2 on the 200 gold
complaints with 7B and 14B (`GOLD_ONLY = True`), compare with the hand labels, then run the winner on all 4,000.

**Result on the gold set (prompt v3):** 14B beat 7B on every field except duration
(hardship type κ 0.48 vs 0.34, remedy κ 0.53 vs 0.24, vulnerability F1 0.72 vs 0.28), so 14B labels the rest.

**Running the rest (`GOLD_ONLY = False`):** 14B takes ~25 s per complaint on a T4, so all 3,800 would take
~26 GPU-hours. Complaints are taken in a fixed random order, so **stopping at any point leaves a random
sample** (aim for at least ~1,500). To go faster, split it: `SHARD = (0, 2)` in one account and `(1, 2)`
in another (Colab or Kaggle) at the same time; each writes its own file and they are merged afterwards.

**Setup:** Colab: Runtime → Change runtime type → **T4 GPU**, secret `HF_Token` with notebook access on.
Kaggle: Accelerator **GPU T4**, Internet on, Add-ons → Secrets → `HF_Token`.
Progress is saved to the private HF repo every few batches; if the session ends, re-run all and it resumes."""))

C.append(code("""!pip -q install -U bitsandbytes
import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"   # less fragmentation on the 15 GB T4
import json, time
import pandas as pd, torch
from huggingface_hub import login, hf_hub_download, HfApi
try:                                   # Colab
    from google.colab import userdata
    _get = userdata.get
except ImportError:                    # Kaggle
    from kaggle_secrets import UserSecretsClient
    _get = UserSecretsClient().get_secret

def secret(*names):
    for n in names:
        try:
            v = _get(n)
            if v: return v
        except Exception:
            pass
    raise RuntimeError(f"Add a secret named {names[0]} and enable notebook access")

assert torch.cuda.is_available(), "Switch the runtime to T4 GPU"
print(torch.cuda.get_device_name(0))
login(token=secret("HF_TOKEN", "HF_Token", "hf_token"))
REPO = "ShubhamOza/words-before-default"
sample = pd.read_parquet(hf_hub_download(REPO, "private/cfpb_label_sample.parquet", repo_type="dataset"))
sample["id"] = sample["id"].astype(str)
print(f"{len(sample):,} narratives, {sample['gold'].sum()} gold")"""))

C.append(md("## Schema, prompt and labeller (identical to the files in `src/wbd/`)"))
C.append(code("%%writefile hardship_schema.py\n" + schema_src))
C.append(code("%%writefile local_llm.py\n" + llm_src))

C.append(md("## Load the model (~5 min the first time: download + 4-bit quantisation)"))
C.append(code("""import importlib, hardship_schema as hs, local_llm as L
importlib.reload(hs); importlib.reload(L)
MODEL_ID = "Qwen/Qwen2.5-14B-Instruct"     # the winner on the gold set; "Qwen/Qwen2.5-7B-Instruct" is ~3x faster
GOLD_ONLY = False   # True: only the 200 gold complaints (model/prompt comparison)
                    # False: the rest, in a fixed random order (skips everything already labelled)
SHARD = (0, 1)      # to split the run over two sessions: (0, 2) in one, (1, 2) in the other
print("prompt version:", hs.PROMPT_VERSION, "| fingerprint:", hs.PROMPT_SHA)   # must match what Claude tells you
assert "unspecified_hardship" in hs.HARDSHIP_TYPES, "old notebook copy - re-upload the latest from the project folder"
model, tok = L.load(MODEL_ID)
used = torch.cuda.memory_allocated() / 1e9
print(f"GPU memory used: {used:.1f} GB")
assert used < (11.5 if "14B" in MODEL_ID else 7), "another model is still in GPU memory: Runtime -> Restart session, then Run all\""""))

C.append(md("## Pilot: the same 5 complaints as the Gemini pilot"))
C.append(code("""pilot = sample.head(5)
t0 = time.time()
recs, failed = L.label_batch_safe(model, tok, list(zip(pilot["id"], pilot["text"])))
sec = time.time() - t0
# a GPU batch takes roughly as long as its longest answer, so 16 at a time costs about the same as 5
print(f"{sec:.0f}s for one batch of 5 -> rough estimate for 4,000 in batches of 16: "
      f"~{sec * len(sample) / 16 / 60:.0f} min; failed: {failed}")
by_id = {r["id"]: r for r in recs}
for _, row in pilot.iterrows():
    print("-" * 100); print(row["issue"], "|", row["text"][:300].replace("\\n", " "), "...")
    print({k: v for k, v in by_id.get(row["id"], {}).items() if k != "id"})"""))

C.append(md("## Full run (resumable)"))
C.append(code("""BATCH, SAVE_EVERY = (4, 5) if "14B" in MODEL_ID else (16, 10)
TAG = f"{MODEL_ID.split('/')[-1].lower()}_{hs.PROMPT_VERSION}"
MAIN_PATH = f"private/labels/{TAG}.jsonl"
LABEL_PATH = MAIN_PATH if SHARD[1] == 1 else f"private/labels/{TAG}_s{SHARD[0]}of{SHARD[1]}.jsonl"
api = HfApi()
assert api.repo_info(REPO, repo_type="dataset").private, "repo must be private"

def read_labels(path):
    try:
        f = hf_hub_download(REPO, path, repo_type="dataset", force_download=True)
        return {r["id"]: r for r in map(json.loads, open(f)) if r}
    except Exception:
        return {}

done = read_labels(LABEL_PATH)                           # this run's own file (resume)
skip = set(done) | set(read_labels(MAIN_PATH))           # plus whatever the main file already has
print(f"this file: {len(done):,} labelled | skipping {len(skip):,} already labelled")

def save():
    with open("labels.jsonl", "w") as f:
        for r in done.values(): f.write(json.dumps(r) + "\\n")
    api.upload_file(path_or_fileobj="labels.jsonl", path_in_repo=LABEL_PATH, repo_id=REPO,
                    repo_type="dataset", commit_message=f"{TAG} hardship labels: {len(done)}")

def run(items, max_new_tokens=320):
    return L.label_batch_safe(model, tok, items, max_new_tokens)   # halves the batch on GPU out-of-memory

# gold first; the rest in a fixed random order (stopping early still leaves a random sample),
# sorted by length only inside small blocks so GPU batches waste less padding
todo = L.plan_order(sample, skip, GOLD_ONLY, block=BATCH * SAVE_EVERY, shard=SHARD)
batches = [todo.iloc[i:i + BATCH] for i in range(0, len(todo), BATCH)]
print(f"{len(todo):,} to label in {len(batches)} batches -> {LABEL_PATH}")

failed_all, t0 = [], time.time()
try:
    for k, b in enumerate(batches, 1):
        recs, failed = run(list(zip(b["id"], b["text"])))
        for r in recs:
            r.update(model=MODEL_ID, prompt_version=hs.PROMPT_VERSION, prompt_sha=hs.PROMPT_SHA)
            done[r["id"]] = r
        failed_all += failed
        if k % SAVE_EVERY == 0 or k == len(batches):
            el = (time.time() - t0) / 60
            save(); print(f"{k}/{len(batches)}  labelled {len(done):,}  failed {len(failed_all)}  "
                          f"{el:.0f} min  (~{el / k * (len(batches) - k):.0f} min left)")
    if failed_all:   # one more try, one at a time with room for a longer answer
        print(f"retrying {len(failed_all)} unparsed answers")
        rows = sample.set_index("id").loc[failed_all]
        still = []
        for cid, text in zip(rows.index, rows["text"]):
            recs, f = run([(cid, text)], max_new_tokens=512)
            for r in recs:
                r.update(model=MODEL_ID, prompt_version=hs.PROMPT_VERSION, prompt_sha=hs.PROMPT_SHA)
                done[r["id"]] = r
            still += f
        print(f"unparseable after retry: {len(still)} ({len(still) / len(todo):.1%} of this run)")
finally:
    save(); print(f"saved {len(done):,} labels to {LABEL_PATH}")"""))

C.append(md("## Quick look at the labels"))
C.append(code("""lab = pd.DataFrame(done.values()).merge(sample[["id", "issue", "gold"]], on="id")
print(f"{len(lab):,} labelled ({lab['gold'].sum()} gold)\\n")
for col in ["hardship_type", "duration", "ability_to_pay", "intent_to_pay", "requested_remedy", "distress"]:
    print(lab[col].value_counts(normalize=True).round(3).to_string(), "\\n")
print("vulnerability:", lab["vulnerability"].explode().value_counts().to_dict())
print("reg_f_concern:", lab["reg_f_concern"].explode().value_counts().to_dict())
pd.crosstab(lab["issue"], lab["hardship_type"]).loc[lambda d: d.sum(1).sort_values(ascending=False).index[:10]]"""))

nb = nbf.v4.new_notebook()
nb["cells"] = C
nb["metadata"] = {"colab": {"provenance": [], "gpuType": "T4"}, "accelerator": "GPU",
                  "kernelspec": {"name": "python3", "display_name": "Python 3"}}
out = ROOT / "notebooks/04b_open_model_labels_colab.ipynb"
nbf.write(nb, out)
print("wrote", out)
