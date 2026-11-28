"""Build report/Lab4_Report.pdf from report/Lab4_Report.md.

Markdown -> HTML (python-markdown, print CSS) -> PDF (Microsoft Edge headless), then render each PDF page
to a PNG (PyMuPDF) so the layout can be checked.
Usage (repo root):  .venv/Scripts/python scripts/build_report.py [report|ailog] [png_out_dir]
  report -> report/Lab4_Report.pdf (default);  ailog -> ai-log/AI_Log.pdf
"""
import os
import subprocess
import sys

import markdown
import pymupdf

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MD = os.path.join(REPO_ROOT, "report", "Lab4_Report.md")
HTML = os.path.join(REPO_ROOT, "report", "Lab4_Report.html")
PDF = os.path.join(REPO_ROOT, "report", "Lab4_Report.pdf")
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"

CSS = """
@page { size: Letter; margin: 0.75in 0.8in; }
html { font-size: 10.5pt; }
body { font-family: "Cambria", "Georgia", serif; line-height: 1.38; color: #111; margin: 0; }
.title-block { text-align: center; margin-bottom: 1.2em; padding-bottom: 0.6em; border-bottom: 1px solid #999; }
.title-block h1 { font-size: 17pt; margin: 0 0 0.25em; }
.title-block p { margin: 0.1em 0; }
.author { font-size: 12pt; }
.affil { color: #444; }
h2 { font-size: 13.5pt; margin: 1.3em 0 0.4em; border-bottom: 1px solid #ccc; padding-bottom: 2px; break-after: avoid; }
h3 { font-size: 11pt; margin: 1em 0 0.3em; break-after: avoid; }
h4 { font-size: 10.5pt; margin: 0.8em 0 0.2em; break-after: avoid; }
h4 + ul { break-before: avoid; }
p { margin: 0.45em 0; text-align: justify; }
ul { margin: 0.4em 0; padding-left: 1.3em; }
li { margin: 0.2em 0; }
code { font-family: Consolas, monospace; font-size: 0.9em; background: #f2f2f2; padding: 0 2px; }
table { border-collapse: collapse; width: 100%; margin: 0.6em 0 0.8em; font-size: 9pt; break-inside: avoid; }
th, td { border: 1px solid #bbb; padding: 3px 6px; vertical-align: top; text-align: left; }
th { background: #eee; }
figure { margin: 0.8em auto; text-align: center; break-inside: avoid; }
figure img { max-width: 88%; max-height: 4.1in; }
figcaption { font-size: 9pt; color: #333; margin-top: 0.3em; }
.placeholder { border: 2px dashed #c00; padding: 1em; color: #c00; text-align: center; margin: 0.8em 0; }
"""


def build(md_path, pdf_path, title, png_dir=None):
    md_path, pdf_path = os.path.abspath(md_path), os.path.abspath(pdf_path)   # Edge needs absolute paths
    html_path = os.path.splitext(pdf_path)[0] + ".html"
    body = markdown.markdown(open(md_path, encoding="utf-8").read(), extensions=["tables", "md_in_html"])
    html = (f'<!doctype html><html><head><meta charset="utf-8"><title>{title}</title>'
            f"<style>{CSS}</style></head><body>{body}</body></html>")
    open(html_path, "w", encoding="utf-8").write(html)
    subprocess.run([EDGE, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={pdf_path}", "file:///" + html_path.replace("\\", "/")],
                   check=True, capture_output=True, timeout=120)
    os.remove(html_path)   # intermediate file
    doc = pymupdf.open(pdf_path)
    print(f"built {pdf_path}: {doc.page_count} pages")
    if png_dir:
        os.makedirs(png_dir, exist_ok=True)
        for i, page in enumerate(doc):
            page.get_pixmap(dpi=80).save(os.path.join(png_dir, f"page{i + 1}.png"))
        print("pages rendered to", png_dir)


DOCS = {
    "report": (MD, PDF, "ARI 510 Lab 4 Report"),
    "ailog": (os.path.join(REPO_ROOT, "ai-log", "AI_Log.md"), os.path.join(REPO_ROOT, "ai-log", "AI_Log.pdf"),
              "ARI 510 Lab 4 AI Use Log"),
}

if __name__ == "__main__":
    # usage: build_report.py [report|ailog] [png_out_dir]   (default: report)
    args = sys.argv[1:]
    which = args.pop(0) if args and args[0] in DOCS else "report"
    build(*DOCS[which], png_dir=args[0] if args else None)
