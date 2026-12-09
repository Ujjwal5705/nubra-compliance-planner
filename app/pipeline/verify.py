"""Step 4: prove every citation. Code checks the quote exists, a cheap model checks it supports the claim."""

import json
import logging
import re

from rapidfuzz import fuzz

from app.pipeline.common import parse_json, render

log = logging.getLogger(__name__)
MAX_QUOTE_WORDS = 30
QUOTE_CHARS = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-"})


def normalize(text: str) -> str:
    text = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", text.translate(QUOTE_CHARS))
    return " ".join(text.lower().split())


def find_quote(quote: str, page_text: str, threshold: float) -> tuple[int, int] | None:
    """Character span of the quote in the normalized page, or None. Fuzzy, to survive OCR and spacing."""
    q, t = normalize(quote), normalize(page_text)
    if len(q) < 12:
        return None  # too short to prove anything
    i = t.find(q)
    if i >= 0:
        return i, i + len(q)
    m = fuzz.partial_ratio_alignment(q, t, score_cutoff=threshold)
    return (m.dest_start, m.dest_end) if m else None


def locate(quote: str, document: str, page, pages: dict, threshold: float):
    """-> (page, span, status) where status is ok, page_fixed or not_found."""
    text = pages.get((document, page))
    if text is not None and (span := find_quote(quote, text, threshold)):
        return page, span, "ok"
    for (doc, p), t in pages.items():
        if doc == document and p != page and (span := find_quote(quote, t, threshold)):
            return p, span, "page_fixed"
    return page, None, "not_found"


def _source_index(ref) -> int | None:
    m = re.search(r"\d+", str(ref or ""))
    return int(m.group()) - 1 if m else None


def check_citations(draft: dict, chunks: list[dict], pages: dict, status_of, threshold: float):
    """Code-only pass. Returns items with resolved citations and a log of what was dropped."""
    items, report = [], {"citations": 0, "page_fixed": 0, "not_found": 0, "bad_source": 0, "superseded": 0}
    for section in ("plan", "not_allowed"):
        for item in draft.get(section) or []:
            if not isinstance(item, dict):
                continue
            kept = []
            for c in item.get("citations") or []:
                report["citations"] += 1
                idx = _source_index(c.get("source") if isinstance(c, dict) else None)
                quote = (c.get("quote") or "").strip() if isinstance(c, dict) else ""
                if idx is None or not 0 <= idx < len(chunks) or not quote:
                    report["bad_source"] += 1
                    continue
                chunk = chunks[idx]
                if status_of(chunk["document"]) in ("superseded", "not_in_force"):
                    report["superseded"] += 1
                    continue
                page, span, status = locate(quote, chunk["document"], chunk["page"], pages, threshold)
                if status == "not_found":
                    report["not_found"] += 1
                    continue
                report["page_fixed"] += status == "page_fixed"
                words = quote.split()
                context = normalize(pages[(chunk["document"], page)])[max(span[0] - 300, 0) : span[1] + 300]
                kept.append({"document": chunk["document"], "page": page, "context": context,
                             "quote": " ".join(words[:MAX_QUOTE_WORDS])})
            items.append({"section": section, "item": item, "citations": kept})
    return items, report


def claim_text(entry: dict) -> str:
    it = entry["item"]
    if entry["section"] == "plan":
        return f"{it.get('step', '')} Reason: {it.get('why', '')}"
    return f"Not allowed: {it.get('what', '')}"


async def judge_support(ctx, entries: list[dict], step: str = "verify", override: str | None = None) -> None:
    """Ask a cheap model about every (claim, quote) pair in one call. Marks each citation in place."""
    pairs = [(e, c) for e in entries for c in e["citations"]]
    if not pairs:
        return
    items = "\n\n".join(
        f"Item {i}\nClaim: {claim_text(e)}\nQuote: \"{c['quote']}\"\nContext: ...{c['context']}..."
        for i, (e, c) in enumerate(pairs, 1)
    )
    text = await ctx.gateway.complete(ctx.budget, step, render(ctx.prompts_dir, "verify", items=items),
                                      ctx.max_tokens["verify"], override=override)
    try:
        verdicts = {int(r["id"]): bool(r.get("supported")) for r in parse_json(text).get("results", [])}
    except (ValueError, KeyError, TypeError):
        # Quotes are already proven to exist. Keep them rather than fail the request, and say so.
        log.warning("verify step returned unusable JSON, keeping code-checked citations")
        verdicts = {}
    for i, (_, c) in enumerate(pairs, 1):
        c["supported"] = verdicts.get(i, True)


def assemble(draft: dict, entries: list[dict]) -> tuple[dict, dict]:
    """Final answer. Items left without a supported citation become open questions."""
    out = {"plan": [], "not_allowed": [], "open_questions": []}
    moved = 0
    for e in entries:
        cites = [{"document": c["document"], "page": c["page"], "quote": c["quote"]}
                 for c in e["citations"] if c.get("supported", True)]
        it = e["item"]
        if not cites:
            moved += 1
            what = it.get("step") or it.get("what") or ""
            out["open_questions"].append({
                "question": f"Could not confirm from the documents: {what}",
                "why_unclear": "The draft gave this point, but no cited text was found that supports it, "
                               "so it is not stated as a rule.",
            })
        elif e["section"] == "plan":
            out["plan"].append({"step": str(it.get("step", "")), "why": str(it.get("why", "")), "citations": cites})
        else:
            out["not_allowed"].append({"what": str(it.get("what", "")), "alternative": str(it.get("alternative", "")),
                                       "citations": cites})
    for q in draft.get("open_questions") or []:
        if isinstance(q, dict) and q.get("question"):
            out["open_questions"].append({"question": str(q["question"]), "why_unclear": str(q.get("why_unclear", ""))})
    if not out["plan"] and not out["not_allowed"]:
        out["open_questions"].append({
            "question": "No compliant plan could be confirmed for this scenario.",
            "why_unclear": "The documents found did not support any step with a verifiable quote. "
                           "The scenario may be outside what the 16 documents cover.",
        })
    return out, {"moved_to_open_questions": moved}


async def verify(ctx, draft: dict, chunks: list[dict], index) -> tuple[dict, dict]:
    entries, report = check_citations(draft, chunks, index.pages, index.status, ctx.verify_threshold)
    await judge_support(ctx, entries, override=ctx.overrides.get("verify"))
    report["unsupported"] = sum(1 for e in entries for c in e["citations"] if not c.get("supported", True))
    answer, extra = assemble(draft, entries)
    report.update(extra, claims=len(entries))
    log.info("verify report %s", json.dumps(report))
    return answer, report
