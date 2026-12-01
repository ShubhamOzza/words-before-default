"""Speaker_Script.md -> Speaker_Script.html (then LibreOffice turns it into .docx). Handles the small subset of
Markdown the script uses: # / ## headings, **bold**, paragraphs, [stage directions], --- rules."""
import html
import re
from pathlib import Path

HERE = Path(__file__).parent
md = (HERE / "Speaker_Script.md").read_text(encoding="utf-8")


def inline(t: str) -> str:
    t = html.escape(t, quote=False)
    t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
    return t


out, para = [], []


def flush():
    if para:
        text = " ".join(para)
        style = ' style="color:#5E6E73;font-style:italic"' if text.startswith("[") else ""
        out.append(f"<p{style}>{inline(text)}</p>")
        para.clear()


for line in md.splitlines():
    if line.startswith("# "):
        flush(); out.append(f"<h1>{inline(line[2:])}</h1>")
    elif line.startswith("## "):
        flush(); out.append(f"<h2>{inline(line[3:])}</h2>")
    elif line.strip() == "---":
        flush()
    elif not line.strip():
        flush()
    else:
        para.append(line.strip())
flush()
css = ("body{font-family:Calibri,Arial,sans-serif;font-size:12pt;line-height:1.4}"
       "h1{font-family:Cambria,serif;color:#0F3D3A;font-size:22pt}"
       "h2{font-family:Cambria,serif;color:#13756D;font-size:15pt;margin-top:18pt}")
(HERE / "Speaker_Script.html").write_text(
    f"<!doctype html><html><head><meta charset='utf-8'><title>Speaker script</title><style>{css}</style></head>"
    f"<body>{''.join(out)}</body></html>", encoding="utf-8")
print("ok")
