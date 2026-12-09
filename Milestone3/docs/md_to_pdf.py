"""Markdown -> styled HTML -> PDF (printed by headless Microsoft Edge or Chrome).

  python docs/md_to_pdf.py docs/QUERY_GUIDE.md          # writes docs/QUERY_GUIDE.html and docs/QUERY_GUIDE.pdf

Collapsible <details> blocks (the Cypher of each template) are opened, so the PDF shows them. Images are referenced
relative to the markdown file (docs/diagrams/*.svg), so the HTML is written next to it. Needs `pip install markdown`.
"""
import shutil
import subprocess
import sys
from pathlib import Path

import markdown

CSS = """@page{size:A4;margin:12mm 12mm 13mm 12mm}
body{font-family:"Segoe UI",Calibri,Arial,sans-serif;font-size:9pt;line-height:1.38;color:#1b1b1b;margin:0}
h1{font-size:17pt;color:#b00010;margin:0 0 2mm}
h2{font-size:12pt;margin:5mm 0 2mm;padding:1mm 2.5mm;background:#1d2733;color:#fff;border-left:4px solid #e10600;
   page-break-after:avoid}
h2 code{background:transparent;color:#fff}
h3{font-size:10pt;margin:4mm 0 1mm;color:#b00010;page-break-after:avoid;border-bottom:1px solid #e3e6ea;padding-bottom:.6mm}
p{margin:1mm 0} ul{margin:.6mm 0 1mm;padding-left:5mm} li{margin:.3mm 0}
table{border-collapse:collapse;width:100%;margin:1.5mm 0 2mm;font-size:8.4pt;page-break-inside:avoid}
th,td{border:1px solid #c9ced6;padding:.7mm 1.5mm;text-align:left;vertical-align:top} th{background:#eef1f5}
code{font-family:Consolas,monospace;font-size:8.2pt;background:#f2f3f5;padding:0 .6mm}
pre{background:#f4f5f7;border:1px solid #d8dce2;padding:1.6mm 2.4mm;white-space:pre-wrap;font-size:7.8pt;
    page-break-inside:avoid}
pre code{background:none;padding:0;font-size:7.8pt}
img{max-width:100%;page-break-inside:avoid;display:block;margin:1mm 0}
details summary{font-weight:600;color:#555;font-size:8.4pt;margin-top:1mm}
"""
BROWSERS = [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            "msedge", "google-chrome", "chromium", "chrome"]


def browser():
    for b in BROWSERS:
        if Path(b).exists() or shutil.which(b):
            return b
    raise SystemExit("No Edge or Chrome found to print the PDF.")


def convert(md_path):
    md_path = Path(md_path).resolve()
    text = md_path.read_text(encoding="utf-8")
    title = next((ln.lstrip("# ").strip() for ln in text.splitlines() if ln.startswith("# ")), md_path.stem)
    body = markdown.markdown(text, extensions=["tables", "fenced_code", "md_in_html", "toc"])
    body = body.replace("<details>", "<details open>")
    html = (f'<!DOCTYPE html><html><head><meta charset="utf-8"><title>{title}</title><style>{CSS}</style></head>'
            f"<body>{body}</body></html>")
    html_path, pdf_path = md_path.with_suffix(".html"), md_path.with_suffix(".pdf")
    html_path.write_text(html, encoding="utf-8")
    subprocess.run([browser(), "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={pdf_path}", html_path.as_uri()],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print("wrote", html_path, "and", pdf_path)


if __name__ == "__main__":
    convert(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parent / "QUERY_GUIDE.md")
