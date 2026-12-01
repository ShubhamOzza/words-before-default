import sys
import nbformat as nbf

out = sys.argv[1]
nb = nbf.v4.new_notebook()
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = []

cells.append(md("""# Words Before Default: text embeddings on GPU (Colab)

Part B of the "When Words Sweat" replication (Netzer, Lemaire & Herzenstein, 2019).
Part A (TF-IDF, run locally) showed that LendingClub loan descriptions add a small but
statistically reliable AUC lift over financial data. This notebook asks whether
**modern text representations** carry more signal than bag-of-words.

It produces, for every loan description:
1. **FinBERT** (`ProsusAI/finbert`) mean-pooled embeddings (768-d) + its sentiment probabilities.
2. **BGE-base** (`BAAI/bge-base-en-v1.5`) sentence embeddings (768-d).
3. *(optional)* a FinBERT model fine-tuned on default, scored on the out-of-time test years.

The outputs go to the **private** Hugging Face dataset repo; the comparison against the
financial baseline runs locally (`python -m wbd.models.replication_embeddings`).

**Before running:** Runtime → Change runtime type → **T4 GPU**. Add your Hugging Face token
as a Colab secret named `HF_TOKEN` (key icon in the left sidebar) and enable notebook access.
Text was PII-masked before upload."""))

cells.append(code("""!pip -q install -U sentence-transformers
import torch, numpy as np, pandas as pd, time, os
from google.colab import userdata
from huggingface_hub import login, hf_hub_download, HfApi
assert torch.cuda.is_available(), "Switch the runtime to a GPU (T4)"
print(torch.cuda.get_device_name(0))
def _hf_token():
    for name in ("HF_TOKEN", "HF_Token", "hf_token"):
        try:
            return userdata.get(name)
        except Exception:
            pass
    raise RuntimeError("Add a Colab secret named HF_TOKEN (key icon, left sidebar) and enable notebook access")
login(token=_hf_token())
REPO = "ShubhamOza/words-before-default"
path = hf_hub_download(REPO, "private/lc_text_slim.parquet", repo_type="dataset")
df = pd.read_parquet(path)
texts = df["text"].fillna("").tolist()
print(f"{len(df):,} loans  default rate {df['default'].mean():.1%}")
df.head()"""))

cells.append(md("## 1. FinBERT: mean-pooled hidden states + sentiment probabilities"))
cells.append(code("""from transformers import AutoTokenizer, AutoModelForSequenceClassification
tok = AutoTokenizer.from_pretrained("ProsusAI/finbert")
fin = AutoModelForSequenceClassification.from_pretrained("ProsusAI/finbert", output_hidden_states=True).cuda().eval().half()

def finbert_features(batch_texts, max_len=256):
    enc = tok(batch_texts, padding=True, truncation=True, max_length=max_len, return_tensors="pt").to("cuda")
    with torch.no_grad():
        out = fin(**enc)
    h = out.hidden_states[-1]                          # last layer, (B, T, 768)
    m = enc["attention_mask"].unsqueeze(-1).to(h.dtype)
    pooled = (h * m).sum(1) / m.sum(1).clamp(min=1)    # mean over real tokens
    probs = out.logits.float().softmax(-1)             # FinBERT labels: positive, negative, neutral
    return pooled.float().cpu().numpy(), probs.cpu().numpy()

t0, embs, sents, B = time.time(), [], [], 128
for i in range(0, len(texts), B):
    e, p = finbert_features(texts[i:i+B]); embs.append(e); sents.append(p)
    if i % (B*100) == 0: print(i, f"{time.time()-t0:.0f}s")
finbert_emb = np.vstack(embs).astype(np.float16)
finbert_sent = np.vstack(sents).astype(np.float32)
print(finbert_emb.shape, f"{time.time()-t0:.0f}s")
print("label order:", fin.config.id2label)"""))

cells.append(md("## 2. BGE-base sentence embeddings"))
cells.append(code("""from sentence_transformers import SentenceTransformer
bge = SentenceTransformer("BAAI/bge-base-en-v1.5", device="cuda")
bge.max_seq_length = 256
t0 = time.time()
bge_emb = bge.encode(texts, batch_size=256, normalize_embeddings=True, show_progress_bar=True,
                     convert_to_numpy=True).astype(np.float16)
print(bge_emb.shape, f"{time.time()-t0:.0f}s")"""))

cells.append(md("## 3. Save and upload to the private dataset repo"))
cells.append(code("""os.makedirs("emb", exist_ok=True)
np.save("emb/ids.npy", df["id"].astype(str).to_numpy())
np.save("emb/finbert_mean.npy", finbert_emb)
np.save("emb/finbert_sentiment.npy", finbert_sent)
np.save("emb/bge_base.npy", bge_emb)
HfApi().upload_folder(folder_path="emb", path_in_repo="private/embeddings", repo_id=REPO,
                      repo_type="dataset", commit_message="FinBERT + BGE embeddings (Colab T4)")
print("uploaded")"""))

cells.append(md("""## 4. (Optional) Fine-tune FinBERT on default

Trains on 2007-2012, scores 2013-2014 (same out-of-time split as Part A). This is a
*text-only* model, so compare its AUC with the TF-IDF text-only AUC from Part A (0.593),
not with the financial models. About 15-25 minutes on a T4."""))
cells.append(code("""RUN_FINETUNE = True
if RUN_FINETUNE:
    from torch.utils.data import DataLoader, TensorDataset
    from sklearn.metrics import roc_auc_score
    tr = df["issue_year"] <= 2012; te = ~tr
    # New 2-class head (repaid / default) replaces FinBERT's 3-class sentiment head: the
    # "MISMATCH ... Reinit" report for classifier.weight/bias is expected.
    model = AutoModelForSequenceClassification.from_pretrained(
        "ProsusAI/finbert", num_labels=2, id2label={0: "repaid", 1: "default"},
        label2id={"repaid": 0, "default": 1}, ignore_mismatched_sizes=True).cuda()
    def loader(mask, shuffle):
        enc = tok(df.loc[mask, "text"].tolist(), padding="max_length", truncation=True, max_length=192, return_tensors="pt")
        y = torch.tensor(df.loc[mask, "default"].to_numpy(), dtype=torch.long)  # column is int8
        return DataLoader(TensorDataset(enc["input_ids"], enc["attention_mask"], y), batch_size=64, shuffle=shuffle)
    dl_tr, dl_te = loader(tr, True), loader(te, False)
    pos_w = float((1 - df.loc[tr, "default"].mean()) / df.loc[tr, "default"].mean())
    loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor([1.0, pos_w], dtype=torch.float32).cuda())
    EPOCHS = 2
    opt = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-5, total_steps=EPOCHS * len(dl_tr), pct_start=0.1)
    scaler = torch.amp.GradScaler("cuda")
    for ep in range(EPOCHS):
        model.train(); t0 = time.time()
        for ids, am, y in dl_tr:
            opt.zero_grad()
            with torch.autocast("cuda", dtype=torch.float16):
                loss = loss_fn(model(input_ids=ids.cuda(), attention_mask=am.cuda()).logits, y.cuda())
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
        model.eval(); ps = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            for ids, am, _ in dl_te:
                ps.append(model(input_ids=ids.cuda(), attention_mask=am.cuda()).logits.float().softmax(-1)[:, 1].cpu())
        p_te = torch.cat(ps).numpy()
        print(f"epoch {ep+1}: test AUC (text only) = {roc_auc_score(df.loc[te, 'default'], p_te):.4f}  ({time.time()-t0:.0f}s)")
    pd.DataFrame({"id": df.loc[te, "id"].astype(str), "p_finetuned": p_te}).to_parquet("emb/finbert_ft_test.parquet")
    HfApi().upload_file(path_or_fileobj="emb/finbert_ft_test.parquet", path_in_repo="private/embeddings/finbert_ft_test.parquet",
                        repo_id=REPO, repo_type="dataset", commit_message="Fine-tuned FinBERT test predictions")
    print("uploaded")"""))

nb["cells"] = cells
nb["metadata"] = {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                  "kernelspec": {"name": "python3", "display_name": "Python 3"}}
nbf.write(nb, out)
print("wrote", out)
