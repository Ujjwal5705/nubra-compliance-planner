"""Render docs/writeup.md to docs/writeup.pdf with headless Chrome (or Edge).

python docs/make_pdf.py [path/to/chrome]
Needs: pip install markdown, and a local Chrome or Edge. Not part of the service.
"""

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import markdown

HERE = Path(__file__).parent
CANDIDATES = [
    "chrome", "google-chrome", "chromium", "msedge",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
]
CSS = """
@page { size: A4; margin: 13mm 14mm; }
body { font-family: 'Segoe UI', Helvetica, Arial, sans-serif; font-size: 9.4pt; line-height: 1.33; color: #111; }
h1 { font-size: 14pt; margin: 0 0 3pt; } h2 { font-size: 10.8pt; margin: 8pt 0 2pt; border-bottom: 1px solid #ccc; }
p, li { margin: 2pt 0; } ul, ol { padding-left: 15pt; margin: 2pt 0; }
table { border-collapse: collapse; font-size: 8.2pt; margin: 3pt 0; width: 100%; }
th, td { border: 1px solid #bbb; padding: 1.5pt 4pt; text-align: left; } th { background: #f0f0f0; }
code { font-family: Consolas, monospace; font-size: 8.4pt; }
"""


def find_browser(arg: str | None) -> str:
    for c in ([arg] if arg else []) + CANDIDATES:
        if c and (shutil.which(c) or Path(c).exists()):
            return shutil.which(c) or c
    raise SystemExit("No Chrome or Edge found. Pass its path as the first argument.")


def main() -> None:
    html = markdown.markdown((HERE / "writeup.md").read_text(encoding="utf-8"), extensions=["tables"])
    page = f"<!DOCTYPE html><html><head><meta charset='utf-8'><style>{CSS}</style></head><body>{html}</body></html>"
    out = HERE / "writeup.pdf"
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "writeup.html"
        src.write_text(page, encoding="utf-8")
        subprocess.run([find_browser(sys.argv[1] if len(sys.argv) > 1 else None), "--headless=new", "--disable-gpu",
                        "--no-pdf-header-footer", f"--print-to-pdf={out}", src.as_uri()],
                       check=True, capture_output=True, timeout=120)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
