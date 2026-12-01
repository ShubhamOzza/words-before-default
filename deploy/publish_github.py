"""Publish a SNAPSHOT of the committed project to GitHub: one fresh commit, no earlier history.

  python deploy/publish_github.py --repo https://github.com/<user>/<repo>.git   # stage, scan, push
  python deploy/publish_github.py                                             # stage and scan only

Why a snapshot: early local commits predate the neutral-framing pass, so full history is never pushed.
What goes in: exactly the files tracked at HEAD (git archive), i.e. code, tests, notebooks, docs, figures and
result files. Never data/, models/, private notes or the private name list (all gitignored).
Gate: every file is scanned with the same private name list as the Hugging Face release; any hit aborts.
"""
from __future__ import annotations

import argparse
import io
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_space import ROOT, scan as scan_files  # noqa: E402

GIT = shutil.which("git") or r"C:\Program Files\Git\cmd\git.exe"
STAGE = ROOT / "deploy" / "_github"


def git(*args, cwd=ROOT, **kw) -> subprocess.CompletedProcess:
    # D: does not record file ownership, so git needs the staging folder marked safe (this call only)
    safe = ["-c", f"safe.directory={Path(cwd).as_posix()}"]
    return subprocess.run([GIT, *safe, *args], cwd=cwd, check=True, capture_output=True, **kw)


def stage() -> list[Path]:
    if STAGE.exists():
        shutil.rmtree(STAGE, onerror=lambda f, p, e: (Path(p).chmod(0o666), f(p)))
    STAGE.mkdir(parents=True)
    tar = git("archive", "--format=tar", "HEAD").stdout
    with tarfile.open(fileobj=io.BytesIO(tar)) as t:
        t.extractall(STAGE, filter="data")
    return sorted(p for p in STAGE.rglob("*") if p.is_file())


def scan(files: list[Path]) -> list[str]:
    return scan_files(files, root=STAGE)


def push(repo: str) -> None:
    name = git("config", "user.name", text=True).stdout.strip()
    email = git("config", "user.email", text=True).stdout.strip()
    if not email.endswith("@users.noreply.github.com"):
        sys.exit("ABORT - commit email is not a GitHub noreply address")
    git("init", "-b", "main", cwd=STAGE)
    git("config", "user.name", name, cwd=STAGE)
    git("config", "user.email", email, cwd=STAGE)
    git("add", "-A", cwd=STAGE)
    git("commit", "-q", "-m", "Words Before Default: code, tests, results, presentation (snapshot)", cwd=STAGE)
    git("remote", "add", "origin", repo, cwd=STAGE)
    helper = os.environ.get("WBD_GIT_CREDENTIAL_HELPER")      # e.g. "!gh auth git-credential" (repo-local only)
    if helper:
        git("config", "credential.helper", "", cwd=STAGE)
        git("config", "--add", "credential.helper", helper, cwd=STAGE)
    subprocess.run([GIT, "-c", f"safe.directory={STAGE.as_posix()}", "push", "-u", "origin", "main", "--force"],
                   cwd=STAGE, check=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo")
    a = ap.parse_args()
    if git("status", "--porcelain", text=True).stdout.strip():
        sys.exit("ABORT - uncommitted changes; commit first (the snapshot is HEAD)")
    files = stage()
    print(f"staged {len(files)} files, {sum(f.stat().st_size for f in files) / 1e6:.1f} MB in {STAGE}")
    hits = scan(files)
    if hits:
        sys.exit("ABORT - forbidden names found:\n  " + "\n  ".join(hits))
    print("scan clean")
    if a.repo:
        push(a.repo)
        print("pushed snapshot to", a.repo)
