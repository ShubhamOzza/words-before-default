"""Hand-label the 200 gold CFPB complaints (blind to every model label).

Run from the project root:   streamlit run tools/gold_labeler.py

- Same schema and definitions as the LLM prompt (src/wbd/features/hardship_schema.py).
- No answer is pre-selected, so the default never anchors the labeller.
- Reference labels for all 200 are drafted by Claude (data/gold/labels_claude.jsonl, never shown here).
  The human labels the first 40 (fixed shuffled order) blind: human-vs-Claude agreement on them is what
  validates the reference set. Labelling beyond 40 is welcome and simply adds evidence.
- Saves after every complaint to data/gold/labels_<annotator>.jsonl, so you can stop and resume any time.
"""
from __future__ import annotations

import html
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from wbd.config import PROCESSED, SEED  # noqa: E402
from wbd.features import hardship_schema as hs  # noqa: E402

GOLD_DIR = ROOT / "data" / "gold"
ANNOTATORS = ["Shubham", "Harsh"]
N_OVERLAP = 40      # the validation subset the human labels blind
# r1 = first pass; r2 = review of the same items after the 4 guideline decisions (round-1 file kept as *_r1)
GUIDE_ROUND = "r2"
RULES_R2 = """**Round 2: four rules changed. Review your 41 and change only what these affect:**
1. **servicing_error** only for an identifiable mistake on the account (payment not applied, wrong withdrawal,
   wrong credit reporting). Poor service (slow refund, can't reach them, no documents) → **none**.
2. New **unspecified_hardship**: can't pay / struggling / fell behind with no outside cause named
   (incl. "payments too high", bankruptcy with no cause). **other** = a specific unlisted cause (school, stolen card).
3. **intent = refuses** also when they say the whole debt is not theirs / not owed (fraud, paid, discharged).
4. **false_or_misleading** only for misstatements WHILE COLLECTING (amount, legal status, fake lawyer/police).
   Loan terms worse than promised at signing → not Reg F (it's a dispute)."""

st.set_page_config(page_title="Gold labels - Words Before Default", layout="wide")


@st.cache_data
def load_items() -> pd.DataFrame:
    s = pd.read_parquet(PROCESSED / "cfpb_label_sample.parquet")
    g = s[s["gold"]].sample(frac=1, random_state=SEED).reset_index(drop=True)
    g["id"] = g["id"].astype(str)
    g["overlap"] = g.index < N_OVERLAP
    return g[["id", "product", "sub_product", "issue", "text", "overlap"]]


def path_for(who: str) -> Path:
    return GOLD_DIR / f"labels_{who.lower()}.jsonl"


def load_labels(who: str) -> dict:
    p = path_for(who)
    if not p.exists():
        return {}
    return {r["id"]: r for r in map(json.loads, p.read_text(encoding="utf-8").splitlines()) if r}


def save_labels(who: str, labels: dict) -> None:
    GOLD_DIR.mkdir(parents=True, exist_ok=True)
    tmp = path_for(who).with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r) + "\n" for r in labels.values()), encoding="utf-8")
    tmp.replace(path_for(who))


guide = hs.PROMPT.split("EXAMPLE")[0].split("- \"id\": copy the id exactly.")[1]
items = load_items()

with st.sidebar:
    who = st.selectbox("Annotator", ANNOTATORS)
    labels = load_labels(who)
    done_ids = set(labels)
    n_done = int(items["id"].isin(done_ids).sum())
    n_ov = int(items.loc[items["overlap"], "id"].isin(done_ids).sum())
    st.progress(n_done / len(items), text=f"{n_done} / {len(items)} labelled")
    st.caption(f"Validation set (the first {N_OVERLAP}): {n_ov} / {N_OVERLAP}")
    n_r2 = sum(str(r.get("guide_version", "")).endswith(GUIDE_ROUND) for r in labels.values())
    st.metric("Round 2 saved", f"{n_r2} / {len(labels)}")
    if n_ov >= N_OVERLAP:
        st.success("Validation set complete - you can stop here.")
    if "idx" not in st.session_state or st.session_state.get("who") != who:
        todo = items.index[~items["id"].isin(done_ids)]
        st.session_state.idx = int(todo[0]) if len(todo) else 0
        st.session_state.who = who
    jump = st.number_input("Go to #", 1, len(items), st.session_state.idx + 1)
    if st.button("Go"):
        st.session_state.idx = int(jump) - 1
        st.rerun()
    with st.expander("Labelling guide (same as the model's prompt)", expanded=False):
        st.text(guide)

i = st.session_state.idx
row = items.iloc[i]
with st.expander("Round 2 rule changes", expanded=i < 3):
    st.markdown(RULES_R2)
prev = labels.get(row["id"], {})

top = st.columns([3, 1])
top[0].subheader(f"#{i + 1}  ·  {row['issue']}")
top[1].markdown(("**VALIDATION SET**" if row["overlap"] else "") + ("  \n✅ already labelled" if prev else ""))
st.caption(f"{row['product']} / {row['sub_product']}  ·  complaint id {row['id']}")
safe = html.escape(row["text"]).replace("$", "&#36;")
st.markdown(f"<div style='white-space:pre-wrap;font-size:1.02rem;line-height:1.55;padding:14px;"
            f"border:1px solid #ccc;border-radius:6px;max-height:420px;overflow-y:auto'>{safe}</div>",
            unsafe_allow_html=True)


def pick(label, options, key):
    """Selectbox with nothing pre-selected unless this item was labelled before."""
    cur = prev.get(key)
    return st.selectbox(label, options, index=options.index(cur) if cur in options else None,
                        placeholder="choose…", key=f"{key}_{row['id']}")


with st.form(f"f_{row['id']}"):
    c1, c2, c3 = st.columns(3)
    with c1:
        ht = pick("Hardship type (main reason)", hs.HARDSHIP_TYPES, "hardship_type")
        du = pick("Duration", hs.DURATION, "duration")
        dis = pick("Distress", ["low", "medium", "high"], "distress")
    with c2:
        ab = pick("Ability to pay (as stated)", hs.ABILITY, "ability_to_pay")
        it = pick("Intent to pay (as stated)", hs.INTENT, "intent_to_pay")
        rr = pick("Requested remedy", hs.REMEDY, "requested_remedy")
    with c3:
        vu = st.multiselect("Vulnerability (about the consumer)", hs.VULNERABILITY,
                            default=prev.get("vulnerability", []), key=f"vu_{row['id']}")
        rf = st.multiselect("Reg F concern (what the lender/collector did)", hs.REG_F,
                            default=prev.get("reg_f_concern", []), key=f"rf_{row['id']}")
        hard = st.checkbox("Hard / ambiguous case", value=prev.get("hard_case", False), key=f"hc_{row['id']}")
    notes = st.text_input("Notes (optional)", value=prev.get("notes", ""), key=f"nt_{row['id']}")
    submitted = st.form_submit_button("Save and next ▶", type="primary")

if submitted:
    missing = [n for n, v in [("hardship type", ht), ("duration", du), ("distress", dis), ("ability", ab),
                              ("intent", it), ("remedy", rr)] if v is None]
    if missing:
        st.error("Please choose: " + ", ".join(missing))
    else:
        rec = hs.normalize({"id": row["id"], "hardship_type": ht, "duration": du, "ability_to_pay": ab,
                            "intent_to_pay": it, "requested_remedy": rr, "vulnerability": vu,
                            "reg_f_concern": rf, "distress": dis, "evidence": ""})
        if rec["duration"] != du:
            st.toast(f"duration set to '{rec['duration']}' to match hardship type '{ht}'")
        rec.update(annotator=who, hard_case=hard, notes=notes, guide_version=f"{hs.PROMPT_VERSION}-{GUIDE_ROUND}",
                   labelled_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))
        labels[row["id"]] = rec
        save_labels(who, labels)
        st.session_state.idx = min(i + 1, len(items) - 1)
        st.rerun()

nav = st.columns([1, 1, 6])
if nav[0].button("◀ Previous", disabled=i == 0):
    st.session_state.idx = i - 1
    st.rerun()
if nav[1].button("Skip ▶", disabled=i == len(items) - 1):
    st.session_state.idx = i + 1
    st.rerun()
