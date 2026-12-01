"""Assemble the release and publish it to Hugging Face (uploaded private; public only with --public).

  python deploy/build_space.py                     # build deploy/_staging and scan it
  python deploy/build_space.py --release --upload  # private MODEL repo: models + code + app + demo video
  python deploy/build_space.py --upload            # private Docker Space (needs a paid HF plan since 2026)

Hosting a Docker Space on the free CPU tier now requires a paid Hugging Face plan, so the default release is a
free private model repo plus the local one-click demo (run_demo.bat) and a recorded walkthrough.

What goes in: the wbd package (code only), the app, three figures, and the three deployed models
(RoBERTa student, brand-blind TF-IDF Reg F bundle, vulnerability detector). Nothing else: no data, no
reports with complaint ids, no private notes, no git history (upload_folder sends a snapshot).
Gate: every staged file - models included, as raw bytes - is scanned for lender brand names and the
author's personal details; any hit aborts the build.
"""
from __future__ import annotations

import argparse
import re
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / "deploy" / "_staging"
SPACE = "ShubhamOza/words-before-default"
RELEASE_REPO = "ShubhamOza/words-before-default-models"
RELEASE_EXTRA = {"deploy/MODEL_CARD.md": "README.md", "run_demo.bat": "run_demo.bat",
                 "deploy/run_local.ps1": "deploy/run_local.ps1",
                 "reports/demo/words_before_default_demo.mp4": "demo/words_before_default_demo.mp4",
                 "docs/presentation/Words_Before_Default.pptx": "presentation/Words_Before_Default.pptx",
                 "docs/presentation/Words_Before_Default.pdf": "presentation/Words_Before_Default.pdf",
                 "docs/presentation/Speaker_Script.docx": "presentation/Speaker_Script.docx"}
STUDENT = Path("models/students/private/students/roberta-base")
COPY = {
    "app/__init__.py": "app/__init__.py", "app/api.py": "app/api.py", "app/ui.py": "app/ui.py",
    "reports/figures/fig_lift.png": "reports/figures/fig_lift.png",
    "reports/figures/fig_groups.png": "reports/figures/fig_groups.png",
    "reports/figures/fig_cfpb_trend.png": "reports/figures/fig_cfpb_trend.png",
    "reports/figures/fig_monitor_text.png": "reports/figures/fig_monitor_text.png",
    "reports/figures/fig_monitor_calibration.png": "reports/figures/fig_monitor_calibration.png",
    "models/distilled/hardship_student.joblib": "models/distilled/hardship_student.joblib",
    "models/treatment/vulnerability.joblib": "models/treatment/vulnerability.joblib",
    **{str(STUDENT / p): str(STUDENT / p) for p in ("meta.json", "heads.pt", "encoder/config.json",
                                                     "encoder/model.safetensors", "encoder/tokenizer.json",
                                                     "encoder/tokenizer_config.json")},
    "deploy/space/Dockerfile": "Dockerfile", "deploy/space/requirements.txt": "requirements.txt",
    "deploy/space/start.sh": "start.sh", "deploy/space/README.md": "README.md",
}
# The forbidden-name patterns (brand names, the author's personal details) live in a PRIVATE, gitignored file
# so the list itself is never published: one regex per line in deploy/forbidden_patterns.txt.
PATTERNS = ROOT / "deploy" / "forbidden_patterns.txt"
_BASE = [rb"c:\\\\users\\\\", rb"hf_[A-Za-z0-9]{20,}", rb"AIza[0-9A-Za-z_-]{20,}", rb"ghp_[A-Za-z0-9]{20,}"]


def forbidden() -> re.Pattern:
    if not PATTERNS.exists():
        sys.exit(f"ABORT - {PATTERNS} is missing; refusing to publish without the private name list")
    extra = [ln.strip().encode() for ln in PATTERNS.read_text(encoding="utf-8").splitlines()
             if ln.strip() and not ln.startswith("#")]
    return re.compile(b"|".join(_BASE + extra), re.I)
LF_FILES = {"start.sh", "Dockerfile", "requirements.txt", "README.md"}


def build(release: bool = False) -> list[Path]:
    if STAGE.exists():
        shutil.rmtree(STAGE)
    for src in sorted((ROOT / "src" / "wbd").rglob("*.py")):
        dst = STAGE / src.relative_to(ROOT)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    files = {**COPY, **RELEASE_EXTRA} if release else COPY
    for src, dst in files.items():
        if release and src == "deploy/space/README.md":
            continue                                             # the model card is the README instead
        d = STAGE / dst
        d.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / src, d)
        if dst in LF_FILES:
            d.write_bytes(d.read_bytes().replace(b"\r\n", b"\n"))
    return sorted(p for p in STAGE.rglob("*") if p.is_file())


def blobs(f: Path):
    """The bytes of a file, plus every member of it if it is a zip container (.pptx/.docx/.xlsx store their
    text compressed, so a raw byte scan alone would miss it)."""
    yield "", f.read_bytes()
    if zipfile.is_zipfile(f):
        with zipfile.ZipFile(f) as z:
            for n in z.namelist():
                yield f"!{n}", z.read(n)


def scan(files: list[Path], root: Path = STAGE) -> list[str]:
    FORBIDDEN = forbidden()
    hits = []
    for f in files:
        for member, data in blobs(f):
            m = FORBIDDEN.search(data)
            if m:
                hits.append(f"{f.relative_to(root)}{member} @ byte {m.start()}")
                break
    return hits


def upload_release(public: bool = False) -> str:
    """Upload while PRIVATE; only after a clean scan and a finished upload is the repo made public (owner's
    decision, 2026-12-01), so a half-uploaded or unscanned state is never visible."""
    from huggingface_hub import HfApi
    api = HfApi()
    api.create_repo(RELEASE_REPO, repo_type="model", private=True, exist_ok=True)
    if not api.model_info(RELEASE_REPO).private:
        api.update_repo_settings(RELEASE_REPO, private=True, repo_type="model")
    api.upload_folder(folder_path=str(STAGE), repo_id=RELEASE_REPO, repo_type="model",
                      commit_message="Release snapshot: models, code, app, demo, presentation", delete_patterns=["*"])
    if public:
        api.update_repo_settings(RELEASE_REPO, private=False, repo_type="model")
    return f"https://huggingface.co/{RELEASE_REPO}"


def upload() -> str:
    from huggingface_hub import HfApi
    api = HfApi()
    api.create_repo(SPACE, repo_type="space", space_sdk="docker", private=True, exist_ok=True)
    info = api.space_info(SPACE)
    if not info.private:
        sys.exit(f"{SPACE} is PUBLIC - refusing to upload (models and app must stay private until the owner decides)")
    api.upload_folder(folder_path=str(STAGE), repo_id=SPACE, repo_type="space",
                      commit_message="Deploy Words Before Default (snapshot)",
                      delete_patterns=["*"])                    # the Space mirrors the staging folder exactly
    return f"https://huggingface.co/spaces/{SPACE}"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--upload", action="store_true")
    ap.add_argument("--release", action="store_true", help="model repo instead of a Space")
    ap.add_argument("--public", action="store_true", help="make the release public after a clean upload")
    a = ap.parse_args()
    files = build(a.release)
    size = sum(f.stat().st_size for f in files) / 1e6
    print(f"staged {len(files)} files, {size:.0f} MB in {STAGE}")
    hits = scan(files)
    if hits:
        sys.exit("ABORT - forbidden names found:\n  " + "\n  ".join(hits))
    print("scan clean: no lender brand names or personal details in any staged file (models included)")
    if a.upload:
        print("published:", upload_release(a.public) if a.release else upload())
