"""Builds notebooks/04d_finetune_student.ipynb (Kaggle 2xT4 or Colab T4). Run from the project root."""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
src = {"hardship_schema.py": (ROOT / "src/wbd/features/hardship_schema.py").read_text(encoding="utf-8"),
       "finetune.py": (ROOT / "src/wbd/models/finetune.py").read_text(encoding="utf-8")}

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
C = [md("""# Words Before Default: fine-tune a small transformer on the 14B labels (distillation, round 2)

Round 1 (TF-IDF / sentence embeddings + logistic regression, on CPU) matched the 14B teacher on the hardship
group but fell clearly short on **intent to pay** and **distress**. Here a transformer is fine-tuned on the
same teacher labels: one shared encoder, one small output layer per field, so one pass gives every label.

- Trains on 3,419 complaints, picks the epoch and Reg F thresholds on 380 validation complaints
  (agreement with the teacher). **The 200 gold complaints are never trained on**: they are only predicted, and
  scored on the laptop against the reference labels.
- Two sizes, one per GPU in parallel: `distilroberta-base` (82M, fast on CPU) and `roberta-base` (125M).
- Results go to the private HF dataset under `private/students/`. Takes ~15-20 minutes.

**Kaggle:** import this notebook, Session options → **GPU T4 x2**, Internet **on**, Secrets → `HF_Token` ticked,
then **Save Version → Save & Run All (Commit)** (you can close the browser).
**Colab** also works (T4, secret `HF_Token`): it then trains the two models one after the other."""),
     code("""import os, subprocess, sys, time
import torch
from huggingface_hub import login, get_token

def hf_token():
    \"\"\"Colab secret -> Kaggle secret -> HF_TOKEN env -> earlier login -> hidden prompt (never stored in the notebook).\"\"\"
    for getter in ("colab", "kaggle"):
        try:
            if getter == "colab":
                from google.colab import userdata; v = userdata.get("HF_Token")
            else:
                from kaggle_secrets import UserSecretsClient; v = UserSecretsClient().get_secret("HF_Token")
            if v: return v
        except Exception as e:   # not on that platform, or secrets unavailable (e.g. Colab run outside its web UI)
            print(f"{getter} secret not available ({type(e).__name__})")
    v = os.environ.get("HF_TOKEN") or get_token()
    if v: return v
    from getpass import getpass
    return getpass("Paste your Hugging Face token (hidden, not saved in the notebook): ").strip()

login(token=hf_token())
N_GPU = torch.cuda.device_count()
print(N_GPU, "GPU(s):", [torch.cuda.get_device_name(i) for i in range(N_GPU)])
assert N_GPU >= 1, "turn on a GPU accelerator" """)]
for name, s in src.items():
    C.append(code(f"%%writefile {name}\n" + s))
C.append(code("""MODELS = ["distilroberta-base", "roberta-base"]
procs, t0 = [], time.time()
for i, m in enumerate(MODELS):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(i % N_GPU), PYTHONUNBUFFERED="1", TOKENIZERS_PARALLELISM="false")
    p = subprocess.Popen([sys.executable, "finetune.py", "--model", m], env=env,
                         stdout=open(f"log_{m}.txt", "w"), stderr=subprocess.STDOUT)
    if N_GPU == 1:
        p.wait()               # one GPU: one model at a time
    procs.append(p)
for p in procs:
    p.wait()
for m, p in zip(MODELS, procs):
    lines = [l for l in open(f"log_{m}.txt").read().splitlines()
             if l.startswith(("epoch", "best", "uploaded", "Traceback", "distil", "roberta")) or "Error" in l]
    print(f"===== {m} (exit code {p.returncode}) =====")
    print("\\n".join(lines[-12:]))
print(f"total {(time.time() - t0) / 60:.0f} min")"""))

nb = nbf.v4.new_notebook()
nb["cells"] = C
nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3"},
                  "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True},
                  "colab": {"gpuType": "T4"}, "accelerator": "GPU"}
out = ROOT / "notebooks/04d_finetune_student.ipynb"
nbf.write(nb, out)
print("wrote", out)
