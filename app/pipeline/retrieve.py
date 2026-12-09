"""Step 2, no LLM: BM25 + embedding search, merged with Reciprocal Rank Fusion, current rules only."""

import datetime as dt
import json
import re
from pathlib import Path

import numpy as np
import yaml
from rank_bm25 import BM25Okapi

from app.errors import ServiceUnavailable

TOKEN = re.compile(r"[a-z0-9]+(?:\.[a-z0-9]+)*")


def tokenize(text: str) -> list[str]:
    return TOKEN.findall(text.lower())


def _date(v) -> dt.date:
    return v if isinstance(v, dt.date) else dt.date.fromisoformat(str(v))


def document_status(meta: dict, as_of: dt.date) -> dict[str, dict]:
    """Status of every document on a given day: not_in_force, superseded, or its stated status."""
    out = {}
    for name, m in meta.items():
        status = m.get("status", "current")
        if _date(m["date"]) > as_of:
            status = "not_in_force"
        elif m.get("replaced_by") and _date(meta[m["replaced_by"]]["date"]) <= as_of:
            status = "superseded"
        out[name] = {**m, "status": status}
    return out


def rrf_merge(ranked_lists: list[list[int]], k: int = 60) -> dict[int, float]:
    scores: dict[int, float] = {}
    for ranked in ranked_lists:
        for rank, idx in enumerate(ranked):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank + 1)
    return scores


class Index:
    def __init__(self, index_dir: Path, supersession_file: Path, retrieval_cfg: dict, as_of: dt.date, encoder=None,
                 reranker=None):
        try:
            self.chunks = [json.loads(line) for line in (index_dir / "chunks.jsonl").read_text("utf-8").splitlines()]
            pages = [json.loads(line) for line in (index_dir / "pages.jsonl").read_text("utf-8").splitlines()]
            self.emb = np.load(index_dir / "embeddings.npy")
        except FileNotFoundError as e:
            raise ServiceUnavailable(f"Search index missing ({e.filename}). Run: python -m ingest.build_index") from None
        self.pages = {(p["document"], p["page"]): p["text"] for p in pages}
        self.cfg = retrieval_cfg
        meta = yaml.safe_load(supersession_file.read_text(encoding="utf-8"))
        self.doc_info = document_status(meta["documents"], as_of)
        self.as_of = as_of
        self.bm25 = BM25Okapi([tokenize(c["text"]) for c in self.chunks])
        if encoder is None:
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(retrieval_cfg["embedding_model"])
            prefix = retrieval_cfg.get("query_prefix", "")

            def encoder(texts):
                return model.encode([prefix + t for t in texts], normalize_embeddings=True)

        self.encode = encoder
        self.rerank = reranker
        if self.rerank is None and retrieval_cfg.get("rerank_model"):
            from sentence_transformers import CrossEncoder

            cross = CrossEncoder(retrieval_cfg["rerank_model"])

            def reranker(query, texts):  # relevance in [0, 1] (sigmoid), one per text
                return cross.predict([(query, t) for t in texts])

            self.rerank = reranker

    def status(self, document: str) -> str:
        return self.doc_info.get(document, {}).get("status", "unknown")

    def search(self, queries: list[str], top_k: int | None = None) -> list[dict]:
        n = self.cfg.get("per_query", 30)
        lists = []
        vecs = self.encode(queries)
        for q, v in zip(queries, vecs):
            lists.append(list(np.argsort(-self.bm25.get_scores(tokenize(q)))[:n]))
            lists.append(list(np.argsort(-(self.emb @ np.asarray(v)))[:n]))
        scores = rrf_merge(lists, self.cfg.get("rrf_k", 60))
        results = []
        for idx, score in scores.items():
            c = self.chunks[idx]
            st = self.status(c["document"])
            if st in ("superseded", "not_in_force", "unknown"):
                continue  # never offered to the model as a source
            if st == "uncertain":
                score *= self.cfg.get("uncertain_weight", 0.5)
            results.append((score, idx))
        results.sort(reverse=True)
        if self.rerank:
            # A cross-encoder reads the scenario and each candidate together, which catches rules the
            # search queries only brushed past. The scenario (queries[0]) is what the answer must cover.
            cands = [i for _, i in results[: self.cfg.get("rerank_candidates", 40)]]
            rel = self.rerank(queries[0], [self.chunks[i]["text"] for i in cands])
            weight = {i: self.cfg.get("uncertain_weight", 0.5) if self.status(self.chunks[i]["document"]) == "uncertain"
                      else 1.0 for i in cands}
            results = sorted(((float(r) * weight[i], i) for r, i in zip(rel, cands)), reverse=True)
        return [{**self.chunks[i], "status": self.status(self.chunks[i]["document"])}
                for _, i in results[: top_k or self.cfg.get("top_k", 12)]]
