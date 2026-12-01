"""Record a captioned walkthrough of the reviewer console (silent video, captions on screen).

  python deploy/record_demo.py      -> reports/demo/words_before_default_demo.mp4 (+ .webm, screenshots)

Starts the API and the console locally (offline), drives the browser with Playwright, and stops both.
All borrower messages are the synthetic examples shipped with the app. Re-run after any app change.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "demo"
PY = sys.executable
ENV = {**os.environ, "PYTHONPATH": f"{ROOT / 'src'}{os.pathsep}{ROOT}", "HF_HUB_OFFLINE": "1",
       "TRANSFORMERS_OFFLINE": "1", "HF_HUB_DISABLE_SYMLINKS_WARNING": "1",
       "WBD_REVIEW_LOG": str(OUT / "_review_log.jsonl")}

CAPTION_JS = """(t) => {
  let d = document.getElementById('wbd-cap');
  if (!d) { d = document.createElement('div'); d.id = 'wbd-cap';
    d.style.cssText = 'position:fixed;left:50%;top:76px;transform:translateX(-50%);z-index:99999;' +
      'max-width:1100px;padding:14px 22px;border-radius:10px;background:rgba(25,25,25,.88);color:#fff;' +
      'font:500 20px/1.35 system-ui,Segoe UI,sans-serif;box-shadow:0 4px 18px rgba(0,0,0,.25)';
    document.body.appendChild(d); }
  d.textContent = t; d.style.display = t ? 'block' : 'none'; }"""


def start() -> list[subprocess.Popen]:
    (OUT / "_review_log.jsonl").unlink(missing_ok=True)
    api = subprocess.Popen([PY, "-m", "uvicorn", "app.api:app", "--port", "8000", "--log-level", "warning"],
                           cwd=ROOT, env=ENV)
    for _ in range(120):
        try:
            httpx.get("http://127.0.0.1:8000/health", timeout=2)
            break
        except httpx.HTTPError:
            time.sleep(1)
    httpx.post("http://127.0.0.1:8000/triage", json={"text": "warm-up"}, timeout=300)
    ui = subprocess.Popen([PY, "-m", "streamlit", "run", "app/ui.py", "--server.port", "8765", "--server.address", "127.0.0.1", "--client.toolbarMode", "viewer", "--server.headless",
                           "true", "--browser.gatherUsageStats", "false"], cwd=ROOT, env=ENV)
    for _ in range(60):
        try:
            httpx.get("http://127.0.0.1:8765", timeout=2)
            break
        except httpx.HTTPError:
            time.sleep(1)
    return [api, ui]


def record() -> Path:
    from playwright.sync_api import sync_playwright
    vid_dir = OUT / "_video"
    shutil.rmtree(vid_dir, ignore_errors=True)
    with sync_playwright() as p:
        b = p.chromium.launch()
        ctx = b.new_context(viewport={"width": 1440, "height": 900}, record_video_dir=str(vid_dir),
                            record_video_size={"width": 1440, "height": 900})
        pg = ctx.new_page()
        cap = lambda t, s=0: (pg.evaluate(CAPTION_JS, t), pg.wait_for_timeout(int(s * 1000)))  # noqa: E731
        def shot(name):                                     # clean screenshot (caption hidden) for the slides
            pg.evaluate("() => { const d = document.getElementById('wbd-cap'); if (d) d.style.visibility = 'hidden'; }")
            pg.screenshot(path=str(OUT / f"shot_{name}.png"))
            pg.evaluate("() => { const d = document.getElementById('wbd-cap'); if (d) d.style.visibility = 'visible'; }")

        def settle(extra=1.5):
            pg.wait_for_timeout(600)
            try:
                pg.get_by_test_id("stStatusWidget").wait_for(state="hidden", timeout=30000)
            except Exception:
                pass
            pg.wait_for_timeout(int(extra * 1000))

        def example(name, caption, scroll=True):
            pg.get_by_test_id("stSelectbox").first.click()
            pg.get_by_role("option", name=name, exact=True).click()
            settle(0.5)
            pg.get_by_role("button", name="Read message").click()
            settle(1.0)
            cap(caption, 5)
            if scroll:
                pg.mouse.move(1000, 500)
                pg.mouse.wheel(0, 500)
                pg.wait_for_timeout(3500)
                pg.mouse.wheel(0, -500)
                pg.wait_for_timeout(800)

        pg.goto("http://localhost:8765", wait_until="networkidle")
        pg.get_by_role("button", name="Read message").wait_for(timeout=60000)
        settle(1.0)
        cap("Words Before Default: reads a borrower's message after a missed payment and recommends "
            "the most supportive, compliant next step. All messages here are synthetic.", 6)
        example("Pay date doesn't match due date",
                "A borrower whose pay date moved. The model is unsure (below 60%), so a person checks first "
                "- and the draft asks for nothing until then.")
        shot("1_paydate")
        example("Laid off, can pay part",
                "Job loss: routed to a hardship specialist, payments paused 30 days, call attempts capped "
                "at 2 per week. The draft offers help, never pressure.")
        shot("2_jobloss")
        example("Says it's paid; too many calls",
                "Says the loan is paid, reports daily calls and a call to a relative: compliance review, "
                "no calls until confirmed, no third-party contact, no payment request.")
        shot("3_dispute")
        example("Recent bereavement",
                "Bereavement detected: vulnerability care, one call per week at most. The draft never "
                "mentions the reason - it is used for routing only.")
        shot("4_bereavement")
        example("Never took this loan",
                "Identity-theft claim: fraud team, collection paused, stop-contact request flagged.")
        shot("5_fraud")
        pg.mouse.wheel(0, 900)
        pg.wait_for_timeout(800)
        cap("A person approves every message. Every decision is written to a tamper-evident log.", 2)
        pg.get_by_label("Reviewer name").fill("Demo Reviewer")
        pg.keyboard.press("Tab")
        settle(0.3)
        pg.get_by_role("button", name="Approve").click()
        settle(1.0)
        pg.wait_for_timeout(3000)
        shot("6_review")
        pg.mouse.wheel(0, -2000)

        pg.get_by_role("tab", name="Contact check").click()
        settle(0.5)
        cap("Contact guardrail: before any call, check quiet hours, the 7-calls-in-7-days limit, "
            "stop-contact requests, attorneys, disputes and bankruptcy.", 2)
        num = pg.get_by_label("Call attempts in the last 7 days")
        num.fill("7")
        num.press("Enter")
        settle(0.3)
        pg.get_by_role("button", name="Check contact").click()
        settle(1.0)
        pg.mouse.move(700, 600)
        pg.mouse.wheel(0, 350)
        pg.wait_for_timeout(600)
        cap("Seven attempts already this week: the eighth call is blocked, with the rule cited.", 5)
        shot("7_contact")
        pg.mouse.wheel(0, -900)

        pg.get_by_role("tab", name="Message check").click()
        settle(0.5)
        box = pg.get_by_role("textbox", name="Draft", exact=True)
        box.fill("Pay the $400 today or we will contact your employer and you could be arrested.")
        pg.keyboard.press("Control+Enter")
        settle(0.3)
        cap("Message guardrail: a non-compliant draft is stopped before a reviewer ever sees it as "
            "'ready to send'.", 1)
        pg.get_by_role("button", name="Check message").click()
        settle(1.0)
        pg.mouse.move(700, 600)
        pg.mouse.wheel(0, 450)
        pg.wait_for_timeout(4500)
        shot("8_message")
        pg.mouse.wheel(0, -900)

        pg.get_by_role("tab", name="Monitoring").click()
        settle(0.5)
        cap("Monitoring: live counts of signals (never text) against a reference band, plus a 2020-2023 "
            "backtest - the hardship mix shifted, the model did not degrade.", 3)
        pg.mouse.move(700, 600)
        pg.mouse.wheel(0, 650)
        pg.wait_for_timeout(4000)
        shot("9_monitor")
        pg.mouse.wheel(0, -2000)

        pg.get_by_role("tab", name="How it works and limits").click()
        settle(0.5)
        cap("Evidence with confidence intervals, and the limits stated plainly.", 3)
        pg.mouse.wheel(0, 700)
        pg.wait_for_timeout(3500)
        shot("10_about")
        cap("", 0.5)
        ctx.close()
        b.close()
    webm = next(vid_dir.glob("*.webm"))
    final = OUT / "words_before_default_demo.webm"
    shutil.move(str(webm), final)
    shutil.rmtree(vid_dir, ignore_errors=True)
    return final


def to_mp4(webm: Path) -> Path:
    import imageio_ffmpeg
    mp4 = webm.with_suffix(".mp4")
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(webm), "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-crf", "23", "-movflags", "+faststart", str(mp4)], check=True)
    return mp4


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    procs = start()
    try:
        webm = record()
    finally:
        for p in procs:
            p.terminate()
    (OUT / "_review_log.jsonl").unlink(missing_ok=True)
    print("video:", webm, "| mp4:", to_mp4(webm))
