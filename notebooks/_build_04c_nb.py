"""Builds notebooks/04c_kaggle_labels.ipynb. Run from the project root."""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
src = {name: (ROOT / path).read_text(encoding="utf-8") for name, path in [
    ("hardship_schema.py", "src/wbd/features/hardship_schema.py"),
    ("local_llm.py", "src/wbd/labeling/local_llm.py"),
    ("run_labels.py", "src/wbd/labeling/run_labels.py")]}

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
C = [md("""# Words Before Default: hardship labels on Kaggle (2 x T4, runs with the browser closed)

Same model (`Qwen/Qwen2.5-14B-Instruct`, 4-bit NF4), prompt v3 and GPU type (T4) as the run validated on
the 200 gold complaints. Kaggle gives **two T4s**: one worker per GPU, each labelling half of the
remaining complaints, so it is ~2x faster than Colab. Complaints are taken in a fixed random order, so
wherever the run stops, the labels are a random sample. Re-running continues where it stopped.

**One-time setup (free; needs a phone-verified Kaggle account):**
1. kaggle.com → Create → New Notebook → File → **Import Notebook** → upload this file.
2. Right panel → Session options: **Accelerator: GPU T4 x2**, **Internet: on**.
3. Add-ons → **Secrets** → add `HF_Token` (your Hugging Face token) and tick it for this notebook.

**Run in the background:** top right **Save Version** → **Save & Run All (Commit)** → Save.
You can close the browser. It stops by itself before Kaggle's 12-hour limit and saves to the private
HF dataset every ~20 complaints per GPU. To see progress, open the version's **Logs**.
To continue later, Save & Run All again (each run uses GPU quota: 30 free hours per week)."""),
     code("""!pip -q install -U bitsandbytes
import os, subprocess, sys, time
import torch
from huggingface_hub import login, snapshot_download
from kaggle_secrets import UserSecretsClient

login(token=UserSecretsClient().get_secret("HF_Token"))   # saved to disk, so the worker processes see it too
N_GPU = torch.cuda.device_count()
print(N_GPU, "GPU(s):", [torch.cuda.get_device_name(i) for i in range(N_GPU)])
assert N_GPU >= 1, "Session options -> Accelerator -> GPU T4 x2" """)]
for name, s in src.items():
    C.append(code(f"%%writefile {name}\n" + s))
C.append(code("""MODEL_ID = "Qwen/Qwen2.5-14B-Instruct"
HOURS = 11.3          # each worker stops cleanly before Kaggle's 12-hour session limit
snapshot_download(MODEL_ID, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"])   # download once
!python -c "import hardship_schema as hs; print('prompt', hs.PROMPT_VERSION, hs.PROMPT_SHA)"

t0 = time.time()
procs = []
for k in range(N_GPU):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(k), PYTHONUNBUFFERED="1")
    hours = HOURS - (time.time() - t0) / 3600
    procs.append(subprocess.Popen(
        [sys.executable, "run_labels.py", "--model", MODEL_ID, "--shard", str(k), str(N_GPU), "--hours", f"{hours:.2f}"],
        env=env, stdout=open(f"log_{k}.txt", "w"), stderr=subprocess.STDOUT))
    while procs[-1].poll() is None:      # start the next worker only after this one has loaded (CPU RAM)
        txt = open(f"log_{k}.txt").read()
        if "model loaded" in txt or "DONE" in txt:
            break
        time.sleep(20)
    print(open(f"log_{k}.txt").read())

def last(k):
    lines = [l for l in open(f"log_{k}.txt").read().splitlines() if l.strip()]
    return lines[-1] if lines else ""

while any(p.poll() is None for p in procs):
    time.sleep(600)
    for k in range(N_GPU):
        print(f"GPU {k}:", last(k))
for k in range(N_GPU):
    print(f"===== GPU {k} (exit code {procs[k].returncode}) =====")
    print("\\n".join(open(f"log_{k}.txt").read().splitlines()[-15:]))"""))

nb = nbf.v4.new_notebook()
nb["cells"] = C
nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3"},
                  "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True}}
out = ROOT / "notebooks/04c_kaggle_labels.ipynb"
nbf.write(nb, out)
print("wrote", out)
