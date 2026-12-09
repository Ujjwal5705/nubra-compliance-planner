"""python -m ingest.build_index : documents/ -> data/index/{pages,chunks}.jsonl + embeddings.npy"""

import json
import logging
import os
from pathlib import Path

import numpy as np
import yaml

from ingest.chunk import chunk_page
from ingest.clean import clean_page, repeated_lines
from ingest.extract import extract

log = logging.getLogger(__name__)

DOCS = Path(os.getenv("DOCS_DIR", "documents"))
INDEX = Path(os.getenv("INDEX_DIR", "data/index"))
SUPERSESSION = Path(os.getenv("SUPERSESSION_FILE", "data/supersession.yaml"))
PIPELINE = Path(os.getenv("PIPELINE_FILE", "config/pipeline.yaml"))


def build() -> None:
    meta = yaml.safe_load(SUPERSESSION.read_text(encoding="utf-8"))["documents"]
    files = sorted(p for p in DOCS.iterdir() if p.suffix.lower() in (".pdf", ".docx"))
    missing = [p.name for p in files if p.name not in meta]
    if missing:
        raise SystemExit(f"Add these documents to {SUPERSESSION} first: {missing}")

    pages, chunks = [], []
    for path in files:
        recs = extract(path, redline=bool(meta[path.name].get("redline")))
        drop = repeated_lines([r["text"] for r in recs])
        for r in recs:
            r["text"] = clean_page(r["text"], drop)
            pages.append(r)
            chunks.extend(chunk_page(r))
        ocr = [r["page"] for r in recs if "ocr" in r["extraction"]]
        log.info("%s: %d pages, OCR on %s", path.name, len(recs), ocr or "none")

    INDEX.mkdir(parents=True, exist_ok=True)
    for name, rows in (("pages", pages), ("chunks", chunks)):
        with open(INDEX / f"{name}.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)

    from sentence_transformers import CrossEncoder, SentenceTransformer

    retrieval = yaml.safe_load(PIPELINE.read_text(encoding="utf-8"))["retrieval"]
    if retrieval.get("rerank_model"):
        CrossEncoder(retrieval["rerank_model"])  # download now, at image build, not on first request
    emb = SentenceTransformer(retrieval["embedding_model"]).encode(
        [c["text"] for c in chunks], batch_size=32, normalize_embeddings=True, show_progress_bar=True
    )
    np.save(INDEX / "embeddings.npy", emb.astype(np.float32))
    log.info("Wrote %d pages, %d chunks to %s", len(pages), len(chunks), INDEX)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    build()
