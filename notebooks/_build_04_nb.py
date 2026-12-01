"""Builds notebooks/04_llm_hardship_labels_colab.ipynb. Run from the project root."""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
schema_src = (ROOT / "src/wbd/features/hardship_schema.py").read_text(encoding="utf-8")

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
C = []
C.append(md("""# Words Before Default: LLM hardship labels (Colab + Gemini free tier)

Labels 4,000 CFPB complaint narratives (installment / payday / personal-loan products and payday-debt
collection) with the collections-oriented hardship schema in `src/wbd/features/hardship_schema.py`.
200 of them are a **gold set** the team labels by hand; agreement on those measures label accuracy.

**Setup (once):**
1. Secrets (key icon) → **Gemini API keys** → import your key. It appears as `GOOGLE_API_KEY`. Turn on notebook access.
2. Your Hugging Face secret (`HF_Token`) stays as it is.
3. No GPU needed: Runtime → Change runtime type → CPU is fine.

**Free-tier behaviour:** 10 narratives per request (split automatically if the server times out), a pause between requests, automatic back-off on
rate limits. Progress is saved to the private HF repo every few batches, so if the daily quota runs out
just re-run the notebook later (or tomorrow) and it continues where it stopped.

**Data note:** narratives are public CFPB data, already scrubbed by CFPB and PII-masked again by us.
On the Gemini *free* tier Google may use prompts to improve its products, which is acceptable for public
data but **not** for real borrower conversations: production would use a paid/no-retention endpoint
or a self-hosted model."""))

C.append(code("""!pip -q install -U google-genai
import json, os, time, random
import pandas as pd
from google.colab import userdata
from huggingface_hub import login, hf_hub_download, HfApi

def secret(*names):
    for n in names:
        try:
            v = userdata.get(n)
            if v: return v
        except Exception:
            pass
    raise RuntimeError(f"Add a Colab secret named {names[0]} and enable notebook access")

login(token=secret("HF_TOKEN", "HF_Token", "hf_token"))
GEMINI_KEY = secret("GOOGLE_API_KEY", "GEMINI_API_KEY")
REPO = "ShubhamOza/words-before-default"
sample = pd.read_parquet(hf_hub_download(REPO, "private/cfpb_label_sample.parquet", repo_type="dataset"))
sample["id"] = sample["id"].astype(str)
print(f"{len(sample):,} narratives, {sample['gold'].sum()} gold")"""))

C.append(md("## Label schema and prompt (identical to `src/wbd/features/hardship_schema.py`)"))
C.append(code("%%writefile hardship_schema.py\n" + schema_src))
C.append(code("""import importlib, hardship_schema as hs
importlib.reload(hs)
print(hs.PROMPT[:1200], "...")"""))

C.append(md("## Pick the model"))
C.append(code("""import re
from google import genai
from google.genai import types
# 10-minute cap per request (a batch of 20 can take a few minutes), so a dropped connection
# raises an error instead of hanging the cell forever
client = genai.Client(api_key=GEMINI_KEY, http_options=types.HttpOptions(timeout=600_000))
models =[m.name for m in client.models.list() if "generateContent" in (getattr(m, "supported_actions", None) or [])]
def version(n):
    m = re.search(r"gemini-(\\d+(?:\\.\\d+)?)", n)
    return float(m.group(1)) if m else 0.0
def rank(n):   # plain stable Flash first, newest version first
    l = n.lower()
    bad = any(x in l for x in ("lite", "image", "tts", "live", "audio", "embedding", "exp", "learnlm", "gemma", "thinking"))
    return (bad, "flash" not in l, "preview" in l, -version(l), l)
candidates = sorted(models, key=rank)
# The list can include models retired for new users, so probe until one answers.
MODEL = None                 # or set it yourself, e.g. MODEL = "models/gemini-3.8-flash"
for cand in ([MODEL] if MODEL else candidates[:6]):
    try:
        client.models.generate_content(model=cand, contents="Reply with OK")
        MODEL = cand; break
    except Exception as e:
        print("skip", cand, "-", str(e)[:90])
print("using:", MODEL)

# Labelling is extraction, not reasoning: low thinking is much faster and avoids server timeouts.
BUSY = ("429", "500", "503", "504", "unavailable", "overloaded", "high demand", "resource_exhausted", "deadline")
def supports(make, tries=6):
    \"\"\"True/False if the API accepts this thinking setting; busy-server errors are retried, not counted.\"\"\"
    for i in range(tries):
        try:
            client.models.generate_content(model=MODEL, contents="Reply with OK",
                                           config=types.GenerateContentConfig(thinking_config=make()))
            return True
        except Exception as e:
            msg = str(e).lower()
            if any(s in msg for s in BUSY):
                wait = 10 * (i + 1); print(f"  server busy, retrying in {wait}s"); time.sleep(wait); continue
            print("  not accepted:", str(e)[:90]); return False
    raise RuntimeError("Gemini is overloaded right now - wait 10-15 minutes and re-run this cell")

THINK = None
for name, make in [("thinking_level=low", lambda: types.ThinkingConfig(thinking_level="low")),
                   ("thinking_budget=0", lambda: types.ThinkingConfig(thinking_budget=0))]:
    try:
        ok = supports(make)
    except RuntimeError:
        raise
    except Exception as e:                 # older SDK without this field
        print("  not available in this SDK:", str(e)[:90]); ok = False
    if ok:
        THINK = make(); print("thinking:", name); break
# Gemini 3+ is tuned for the default temperature (1.0); forcing 0 can cause looping and very slow answers.
TEMP = None if version(MODEL.lower()) >= 3 else 0.0
print("temperature:", "default" if TEMP is None else TEMP)"""))

C.append(md("## Pilot: 5 narratives, read them before running the full set"))
C.append(code("""class TooSlow(Exception):
    \"\"\"The request is too big to finish in time; the caller splits the batch.\"\"\"

def call_llm(prompt, max_retries=10):   # ~15 min of back-off covers short free-tier overloads
    cfg = types.GenerateContentConfig(temperature=TEMP, response_mime_type="application/json",
                                      thinking_config=THINK)
    for attempt in range(max_retries):
        try:
            return client.models.generate_content(model=MODEL, contents=prompt, config=cfg).text
        except Exception as e:
            msg = str(e); low = msg.lower()
            if "perday" in low or "per day" in low:
                raise RuntimeError("DAILY_QUOTA") from e
            if "504" in msg or any(s in low for s in ("deadline", "timed out", "timeout")):
                if attempt >= 1:
                    raise TooSlow() from e          # failed twice: smaller pieces instead of more waiting
                print("  server timeout, retrying once in 15s"); time.sleep(15); continue
            if any(s in low for s in ("429", "resource_exhausted", "503", "500", "unavailable", "overloaded")):
                wait = min(120, 10 * 2 ** attempt) + random.random() * 3
                print(f"  rate-limited/unavailable, waiting {wait:.0f}s"); time.sleep(wait); continue
            raise
    raise RuntimeError("too many retries")

pilot = sample.head(5)
t0 = time.time(); print("calling", MODEL, "...")
out = hs.parse_response(call_llm(hs.build_batch_prompt(list(zip(pilot["id"], pilot["text"])))))
print(f"answered in {time.time() - t0:.0f}s")
for (_, row), lab in zip(pilot.iterrows(), out):
    print("-" * 100); print(row["issue"], "|", row["text"][:400].replace("\\n", " "), "...")
    print({k: v for k, v in lab.items() if k != "id"})"""))

C.append(md("## Full run (resumable)"))
C.append(code("""BATCH, PAUSE, SAVE_EVERY = 10, 4.0, 10
LABEL_PATH = "private/labels/llm_labels.jsonl"
api = HfApi()
done = {}
try:
    p = hf_hub_download(REPO, LABEL_PATH, repo_type="dataset", force_download=True)
    for line in open(p):
        r = json.loads(line); done[r["id"]] = r
except Exception:
    pass
print(f"already labelled: {len(done):,}")

def save():
    with open("llm_labels.jsonl", "w") as f:
        for r in done.values(): f.write(json.dumps(r) + "\\n")
    api.upload_file(path_or_fileobj="llm_labels.jsonl", path_in_repo=LABEL_PATH, repo_id=REPO,
                    repo_type="dataset", commit_message=f"LLM hardship labels: {len(done)} ({MODEL})")

# gold set first, so accuracy can be measured even if the quota stops the run early
todo = pd.concat([sample[sample["gold"]], sample[~sample["gold"]]])
todo = todo[~todo["id"].isin(done)]
batches = [todo.iloc[i:i + BATCH] for i in range(0, len(todo), BATCH)]
print(f"{len(todo):,} to label in {len(batches)} requests")

def label_items(items):
    \"\"\"Label a list of (id, text); on timeout or malformed JSON, split in half and retry.\"\"\"
    try:
        return hs.parse_response(call_llm(hs.build_batch_prompt(items)))
    except (TooSlow, json.JSONDecodeError) as e:
        if len(items) == 1:
            print("  skipped", items[0][0], type(e).__name__, "(a re-run will retry it)"); return []
        h = len(items) // 2
        print(f"  {type(e).__name__}: splitting {len(items)} -> {h} + {len(items) - h}")
        return label_items(items[:h]) + label_items(items[h:])

t0 = time.time()
try:
    for k, b in enumerate(batches, 1):
        ids = set(b["id"])
        for r in label_items(list(zip(b["id"], b["text"]))):
            if r["id"] in ids:
                r["model"] = MODEL; done[r["id"]] = r
        el = (time.time() - t0) / 60
        print(f"{k}/{len(batches)}  labelled {len(done):,}  {el:.1f} min  (~{el / k * (len(batches) - k):.0f} min left)")
        if k % SAVE_EVERY == 0:
            save()
        time.sleep(PAUSE)
except RuntimeError as e:
    if str(e) == "DAILY_QUOTA": print("Daily free quota reached - progress saved; re-run later to continue.")
    else: raise
finally:
    save(); print(f"saved {len(done):,} labels")"""))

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
nb["metadata"] = {"colab": {"provenance": []}, "kernelspec": {"name": "python3", "display_name": "Python 3"}}
out = ROOT / "notebooks/04_llm_hardship_labels_colab.ipynb"
nbf.write(nb, out)
print("wrote", out)
