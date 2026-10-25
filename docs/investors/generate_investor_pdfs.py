import os
import re
import subprocess
import markdown_it

INVESTORS_DIR = "/Users/engmare/personal-projects/crawler/docs/investors"
CHROME_PATH = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

DOCS = [
    {
        "src": os.path.join(INVESTORS_DIR, "NYLON_THE_SIMPLE_INVESTOR_GUIDE.md"),
        "html_tmp": "/tmp/nylon_doc0_simple_investor_guide.html",
        "pdf_out": os.path.join(INVESTORS_DIR, "Nylon_The_Simple_Investor_Guide.pdf"),
        "title": "Nylon AI - The Simple, Complete Investor Guide"
    },
    {
        "src": os.path.join(INVESTORS_DIR, "01_NYLON_EXECUTIVE_VISION.md"),
        "html_tmp": "/tmp/nylon_doc1_executive_vision.html",
        "pdf_out": os.path.join(INVESTORS_DIR, "Nylon_Executive_Vision.pdf"),
        "title": "Nylon AI - Executive Overview & Investment Thesis"
    },
    {
        "src": os.path.join(INVESTORS_DIR, "02_NYLON_TECHNICAL_TRACTION_REPORT.md"),
        "html_tmp": "/tmp/nylon_doc2_technical_traction.html",
        "pdf_out": os.path.join(INVESTORS_DIR, "Nylon_Technical_Traction_Report.pdf"),
        "title": "Nylon AI - Technical Traction & Architecture Report"
    },
    {
        "src": os.path.join(INVESTORS_DIR, "03_NYLON_ECONOMIC_AND_DATACENTER_VISION.md"),
        "html_tmp": "/tmp/nylon_doc3_economic_datacenter_vision.html",
        "pdf_out": os.path.join(INVESTORS_DIR, "Nylon_Economic_And_DataCenter_Vision.pdf"),
        "title": "Nylon AI - The Grand Economic & Infrastructure Thesis"
    }
]

CSS_STYLES = """
@page {
  size: letter;
  margin: 18mm 16mm 18mm 16mm;
}

body {
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
  color: #1e293b;
  line-height: 1.55;
  font-size: 10pt;
  max-width: 820px;
  margin: 0 auto;
  padding: 0;
}

h1 {
  font-size: 21pt;
  line-height: 1.2;
  font-weight: 800;
  margin-top: 0;
  margin-bottom: 4px;
  color: #0f172a;
  letter-spacing: -0.5px;
}

h2 {
  font-size: 13.5pt;
  font-weight: 700;
  margin-top: 20px;
  margin-bottom: 8px;
  border-bottom: 1.5px solid #e2e8f0;
  padding-bottom: 4px;
  color: #0f172a;
  page-break-after: avoid;
}

h3 {
  font-size: 11pt;
  font-weight: 700;
  margin-top: 14px;
  margin-bottom: 6px;
  color: #1e293b;
  page-break-after: avoid;
}

p, li {
  color: #334155;
  margin-bottom: 8px;
  text-align: justify;
}

ul, ol {
  margin-top: 4px;
  margin-bottom: 10px;
  padding-left: 20px;
}

li {
  margin-bottom: 4px;
}

strong {
  color: #0f172a;
  font-weight: 600;
}

a {
  color: #2563eb;
  text-decoration: none;
}

code {
  font-family: "SF Mono", Menlo, Monaco, Consolas, monospace;
  font-size: 8.5pt;
  background-color: #f1f5f9;
  padding: 2px 5px;
  border-radius: 4px;
  color: #0f172a;
  border: 1px solid #e2e8f0;
}

pre {
  background-color: #0f172a;
  color: #f8fafc;
  border-radius: 6px;
  padding: 10px 14px;
  font-size: 8pt;
  line-height: 1.45;
  font-family: "SF Mono", Menlo, Monaco, Consolas, monospace;
  overflow-x: hidden;
  page-break-inside: avoid;
  margin: 10px 0;
}

pre code {
  background-color: transparent;
  color: #f8fafc;
  border: none;
  padding: 0;
  font-size: 8pt;
}

table {
  width: 100%;
  border-collapse: collapse;
  margin: 12px 0;
  font-size: 8.5pt;
  page-break-inside: avoid;
}

th, td {
  border: 1px solid #cbd5e1;
  padding: 6px 10px;
  text-align: left;
}

th {
  background-color: #f8fafc;
  font-weight: 700;
  color: #0f172a;
}

tr:nth-child(even) td {
  background-color: #f8fafc;
}

hr {
  border: 0;
  border-top: 1px solid #e2e8f0;
  margin: 16px 0;
}

blockquote {
  border-left: 3.5px solid #2563eb;
  margin: 10px 0;
  padding: 8px 14px;
  background-color: #eff6ff;
  border-radius: 0 6px 6px 0;
}

blockquote p {
  color: #1e40af;
  margin: 0;
  font-style: italic;
}

.katex-display {
  margin: 10px 0 !important;
}
"""

def generate_pdf(doc_info):
    print(f"Reading {doc_info['src']}...")
    with open(doc_info["src"], "r", encoding="utf-8") as f:
        md_content = f.read()

    md = markdown_it.MarkdownIt("commonmark").enable("table").enable("strikethrough")
    html_body = md.render(md_content)

    html_full = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>{doc_info['title']}</title>
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.8/dist/katex.min.css">
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.8/dist/katex.min.js"></script>
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.8/dist/contrib/auto-render.min.js"
    onload="renderMathInElement(document.body, {{
        delimiters: [
            {{left: '$$', right: '$$', display: true}},
            {{left: '$', right: '$', display: false}}
        ]
    }});"></script>
<style>
{CSS_STYLES}
</style>
</head>
<body>
{html_body}
</body>
</html>"""

    with open(doc_info["html_tmp"], "w", encoding="utf-8") as f:
        f.write(html_full)

    print(f"Compiling {doc_info['pdf_out']} using Chrome headless...")
    cmd = [
        CHROME_PATH,
        "--headless",
        "--disable-gpu",
        "--no-pdf-header-footer",
        "--run-all-compositor-stages-before-draw",
        "--virtual-time-budget=4000",
        f"--print-to-pdf={doc_info['pdf_out']}",
        f"file://{doc_info['html_tmp']}"
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if os.path.exists(doc_info["pdf_out"]):
        size_kb = os.path.getsize(doc_info["pdf_out"]) / 1024
        print(f"SUCCESS: Generated {doc_info['pdf_out']} ({size_kb:.1f} KB)")
    else:
        print(f"ERROR: Failed to generate PDF. Exit code: {res.returncode}, Stderr: {res.stderr}")

if __name__ == "__main__":
    for doc in DOCS:
        generate_pdf(doc)
    print("\nAll investor documents compiled successfully!")
