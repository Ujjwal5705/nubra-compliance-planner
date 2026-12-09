"""Clause-aware chunking. A chunk never crosses a page, so its page number is exact."""

import re

# 10.8 / 3.4.1.1. / C. / a) / 4) / (1) / (a) / IV.
CLAUSE = re.compile(
    r"^\s*((?:\d{1,3}\.)+\d{0,3}|\d{1,3}\)|[A-Z]\.|[a-z]\)|\([a-z0-9]{1,4}\)|[IVX]{1,5}\.)(?=\s|$)"
)
MIN_WORDS, MAX_WORDS = 120, 380


def _join(lines: list[str]) -> str:
    """Rejoin wrapped lines and words split by a line-end hyphen."""
    text = "\n".join(line.strip() for line in lines if line.strip())
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    return re.sub(r"\s+", " ", text).strip()


def split_clauses(text: str) -> list[tuple[str | None, str]]:
    groups: list[tuple[str | None, list[str]]] = [(None, [])]
    for line in text.splitlines():
        m = CLAUSE.match(line)
        if m:
            groups.append((m.group(1), []))
        groups[-1][1].append(line)
    return [(label, _join(lines)) for label, lines in groups if _join(lines)]


def chunk_page(record: dict) -> list[dict]:
    """Merge small clauses up to MIN_WORDS, split anything over MAX_WORDS."""
    chunks, label, buf = [], None, []

    def flush():
        words = " ".join(buf).split()
        for j in range(0, len(words), MAX_WORDS):
            chunks.append({"clause": label, "text": " ".join(words[j : j + MAX_WORDS])})

    for clause, text in split_clauses(record["text"]):
        if not buf:
            label = clause
        buf.append(text)
        if len(" ".join(buf).split()) >= MIN_WORDS:
            flush()
            buf = []
    if buf:
        flush()

    doc_no = record["document"][:2]
    page = record["page"] if record["page"] is not None else "x"
    return [
        {
            "chunk_id": f"{doc_no}#p{page}#{i}",
            "document": record["document"],
            "page": record["page"],
            "clause": c["clause"],
            "text": c["text"],
            "extraction": record["extraction"],
        }
        for i, c in enumerate(chunks)
    ]
