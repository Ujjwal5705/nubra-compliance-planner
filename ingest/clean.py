"""Page text cleanup: headers, footers, page numbers and superseded footnote wording."""

import re
from collections import Counter

PAGE_NO = re.compile(r"^\s*(page\s+\d+\s+of\s+\d+|\d{1,3})\s*$", re.IGNORECASE)
# Regulations quote the old wording in footnotes. Keep the "Substituted ... w.e.f." note, drop the old text.
PRIOR_TEXT = re.compile(
    r"(Prior to its (?:substitution|omission|amendment)[^\n]*)\n.*?(?=^\s*\d{1,3}\s+[A-Z]|\Z)", re.DOTALL | re.MULTILINE
)


def _norm(line: str) -> str:
    return re.sub(r"\d+", "#", line.strip().lower())


def _edges(page: str, n: int = 4) -> set[str]:
    lines = [_norm(line) for line in page.splitlines() if line.strip()]
    return set(lines[:n] + lines[-n:])


def repeated_lines(pages: list[str], min_pages: int = 3) -> set[str]:
    """Lines near the top or bottom (digits ignored) found on more than half the pages: letterheads, footers."""
    if len(pages) < min_pages:
        return set()
    counts = Counter(n for p in pages for n in _edges(p))
    return {n for n, c in counts.items() if c > len(pages) / 2}


def clean_page(text: str, drop: set[str] = frozenset()) -> str:
    text = text.replace("­", "").replace("ﬁ", "fi").replace("ﬂ", "fl")
    text = re.sub("[]", "-", text)  # Wingdings bullets
    text = PRIOR_TEXT.sub(r"\1 [old wording removed]\n", text)
    edges = _edges(text)
    lines = [
        line.rstrip()
        for line in text.splitlines()
        if not PAGE_NO.match(line) and not (_norm(line) in drop and _norm(line) in edges)
    ]
    return "\n".join(lines).strip()
