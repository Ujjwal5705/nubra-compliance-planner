"""Step 3: the strong model writes plan / not_allowed / open_questions from numbered sources."""

from app.errors import UpstreamError
from app.pipeline.common import parse_json, render


def format_sources(chunks: list[dict], doc_info: dict) -> str:
    out = []
    for i, c in enumerate(chunks, 1):
        page = "no page numbers (Word file)" if c["page"] is None else f"page {c['page']}"
        clause = f", clause {c['clause']}" if c.get("clause") else ""
        info = doc_info.get(c["document"], {})
        head = f"[S{i}] ({c['document']}, {page}{clause}, {info.get('type', '?')}, {info.get('date', '?')}, " \
               f"{c['status'].upper()})"
        notes = [info.get("note"), (info.get("page_notes") or {}).get(c["page"])]
        note = "".join(f"\nNOTE: {n}" for n in notes if n)
        out.append(f"{head}{note}\n{c['text']}")
    return "\n\n".join(out)


async def draft(ctx, scenario: str, chunks: list[dict], doc_info: dict) -> dict:
    messages = render(ctx.prompts_dir, "draft", scenario=scenario, as_of=ctx.as_of.isoformat(),
                      sources=format_sources(chunks, doc_info))
    call = dict(override=ctx.overrides.get("draft"))
    text = await ctx.gateway.complete(ctx.budget, "draft", messages, ctx.max_tokens["draft"], **call)
    try:
        return parse_json(text)
    except ValueError:
        pass
    # One repair attempt, then a clean error rather than a half-parsed answer.
    messages += [{"role": "assistant", "content": text},
                 {"role": "user", "content": "That reply was not valid JSON, or it was cut off. Send the answer again as valid JSON only, "
                                    "with each step and reason kept to one or two sentences."}]
    text = await ctx.gateway.complete(ctx.budget, "draft", messages, ctx.max_tokens["draft"], **call)
    try:
        return parse_json(text)
    except ValueError:
        raise UpstreamError("The draft model returned invalid JSON twice") from None
