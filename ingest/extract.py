"""Turn each source file into page records: {document, page, text, extraction}.

PDF pages keep their 1-based PDF index as the page number. Word files have no pages,
so they become one record with page=None (documented in the README).
"""

import io
import logging
from pathlib import Path

import docx
import pymupdf
from PIL import Image

log = logging.getLogger(__name__)

OCR_DPI = 250
OCR_GAIN = 1.15  # OCR text replaces extracted text only if it reads 15% more words
MIN_WORDS = 40


def _is_struck(span_rect: pymupdf.Rect, lines: list[pymupdf.Rect]) -> bool:
    """A redline deletion is drawn as a thin line through the middle of the text."""
    mid = (span_rect.y0 + span_rect.y1) / 2
    for ln in lines:
        overlap = min(ln.x1, span_rect.x1) - max(ln.x0, span_rect.x0)
        if overlap > span_rect.width * 0.5 and abs((ln.y0 + ln.y1) / 2 - mid) < span_rect.height * 0.2:
            return True
    return False


def _text_without_strikes(page: pymupdf.Page) -> str:
    lines = [d["rect"] for d in page.get_drawings() if d["rect"].height < 2 and d["rect"].width > 3]
    out = []
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            kept = [s["text"] for s in line["spans"] if not _is_struck(pymupdf.Rect(s["bbox"]), lines)]
            if "".join(kept).strip():
                out.append("".join(kept))
        out.append("")
    return "\n".join(out)


def _hidden_strips(page: pymupdf.Page) -> list[pymupdf.Rect]:
    """Line-shaped images in the body with no extractable words under them.

    Docs 03, 10 and 12 draw some sentences as tiny images stretched over a text line, so plain
    extraction drops them while the rendered page still shows them.
    """
    words = [pymupdf.Rect(w[:4]) for w in page.get_text("words")]
    strips = []
    for img in page.get_image_info():
        r = pymupdf.Rect(img["bbox"])
        line_shaped = r.height < 30 and r.width > 40 and r.y0 > 100
        if line_shaped and not any((w & r).get_area() > 0.5 * w.get_area() for w in words if w.intersects(r)):
            strips.append(r)
    return strips


def _ocr(page: pymupdf.Page, clip: pymupdf.Rect | None = None) -> str:
    import pytesseract

    pix = page.get_pixmap(dpi=OCR_DPI, clip=clip)
    config = "--psm 7" if clip else ""  # a strip is a single text line
    return pytesseract.image_to_string(Image.open(io.BytesIO(pix.tobytes("png"))), config=config).strip()


def _text_with_hidden_lines(page: pymupdf.Page, strips: list[pymupdf.Rect]) -> str:
    """Page text with each hidden strip OCR'd and put back where it sits on the page."""
    items = [(line["bbox"][1], line["bbox"][0], "".join(s["text"] for s in line["spans"]))
             for b in page.get_text("dict")["blocks"] for line in b.get("lines", [])]
    items += [(r.y0, r.x0, _ocr(page, clip=r)) for r in strips]
    items.sort()
    out: list[list] = []  # [y, [(x, text)]]
    for y, x, text in items:
        if out and abs(out[-1][0] - y) < 4:  # same visual line
            out[-1][1].append((x, text))
        else:
            out.append([y, [(x, text)]])
    return "\n".join(" ".join(t for _, t in sorted(parts)) for _, parts in out)


def extract_pdf(path: Path, redline: bool = False) -> list[dict]:
    pages = []
    for i, page in enumerate(pymupdf.open(path), start=1):
        text = _text_without_strikes(page) if redline else page.get_text()
        method = "text"
        # OCR would read struck-out words back in, so redlines never use it.
        if not redline:
            try:
                if strips := _hidden_strips(page):
                    text, method = _text_with_hidden_lines(page, strips), "text+ocr"
                elif len(text.split()) < MIN_WORDS:
                    ocr = _ocr(page)
                    if len(ocr.split()) >= max(len(text.split()) * OCR_GAIN, 1):
                        text, method = ocr, "ocr"
            except Exception as e:  # noqa: BLE001  tesseract may be missing locally: keep plain text, say so
                log.warning("OCR failed on %s p%d: %s", path.name, i, e)
        pages.append({"document": path.name, "page": i, "text": text, "extraction": method})
    return pages


def extract_docx(path: Path) -> list[dict]:
    """Paragraphs and table rows in body order."""
    d = docx.Document(str(path))
    parts = []
    for el in d.element.body.iterchildren():
        tag = el.tag.rsplit("}", 1)[-1]
        if tag == "p":
            parts.append(docx.text.paragraph.Paragraph(el, d).text)
        elif tag == "tbl":
            for row in docx.table.Table(el, d).rows:
                cells = []
                for c in row.cells:  # merged cells repeat, keep each once
                    if c.text.strip() and c.text not in cells:
                        cells.append(c.text.strip())
                parts.append(" | ".join(cells))
    return [{"document": path.name, "page": None, "text": "\n".join(parts), "extraction": "docx"}]


def extract(path: Path, redline: bool = False) -> list[dict]:
    if path.suffix.lower() == ".docx":
        return extract_docx(path)
    return extract_pdf(path, redline=redline)
