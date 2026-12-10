# Compliance Planner

Give it a business scenario about algorithmic trading in India. It answers with a compliant plan, the parts that are not allowed (with the nearest allowed alternative) and the questions the rules leave open. It uses only the 16 SEBI and NSE documents in `documents/`, and every plan step comes with a citation: document, page and a short exact quote.

This is an engineering exercise, not legal advice.

## Quick start

```bash
git clone https://github.com/Ujjwal5705/nubra-compliance-planner.git
cd nubra-compliance-planner
cp .env.example .env          # put your API keys in .env
# Set BEDROCK_API_KEY for the shipped config, or see Using other providers below.
docker compose up             # builds the image and serves http://localhost:8000
```

The first build takes about 10 minutes. It installs Tesseract, downloads the embedding model and builds the search index (OCR included) inside the image, so later starts take seconds.

```bash
curl -X POST localhost:8000/v1/plan -H "Content-Type: application/json" \
  -d '{"scenario": "A fintech app with no SEBI registration wants to place orders for its users through a broker API using one shared API key."}'
```

The service starts even without keys. `GET /health` answers, and `/v1/plan` then returns a clear error naming the missing variable.

## Configure models and keys

All models live in `config/models.yaml`. Adding, removing or swapping a model is a config change only. The folder is mounted into the container, so no rebuild is needed.

```yaml
models:
  - id: small-fast                  # your name for it
    api: openai                     # openai | anthropic | bedrock
    base_url: https://api.example.com/v1
    api_key_env: SMALL_FAST_KEY     # the key is read from this environment variable
    model: provider-model-name
    price_per_million_tokens: {input: 0.15, output: 0.60}
    limits: {requests_per_minute: 60, tokens_per_minute: 100000}
    # optional:
    timeout_s: 30                   # default LLM_TIMEOUT_S
    extra_body: {reasoning_effort: low}   # merged into every request body
    temperature: 0                  # default 0, null = not sent (some models reject it)
    max_tokens_field: max_tokens    # OpenAI GPT-5 models need max_completion_tokens
```

* `api: openai` is any OpenAI-compatible Chat Completions endpoint (OpenAI, Groq, OpenRouter, vLLM, Ollama, Bedrock Mantle...). `base_url` ends before `/chat/completions`.
* `api: anthropic` is the Anthropic Messages API. `base_url` ends before `/messages`, for example `https://api.anthropic.com/v1`.
* `api: bedrock` is an extra: the Amazon Bedrock Converse API with a Bedrock API key. It exists because on Bedrock our Claude and Kimi K3 models are only served through Converse. `base_url` is `https://bedrock-runtime.<region>.amazonaws.com`.

Put one line per `api_key_env` in `.env`. The shipped config uses Amazon Bedrock, so it needs only `BEDROCK_API_KEY`.

### Using other providers

Ready-made configs are in `config/examples/`. Copy one over `config/models.yaml`, add its keys to `.env`, delete `config/selected.yaml` (or re-run `optimize`) and restart:

| File | Provider | Tested |
|---|---|---|
| `config/models.yaml` (shipped) | Amazon Bedrock: gpt-oss, DeepSeek, Claude, Kimi | live: eval, optimize, load |
| `config/examples/models.groq.yaml` | Groq (OpenAI-compatible) | live: 3 scenarios, `reports/eval_groq_smoke.csv` |
| `config/examples/models.openai-anthropic.yaml` | OpenAI and Anthropic, direct | request format unit-tested. A live run was not possible: both accounts had no credit. |
| `config/examples/models.ollama-anthropic.yaml` | Local Ollama through its Anthropic Messages API | live: the `anthropic` adapter's requests were accepted (HTTP 200) and replies and token usage parsed. A full plan from a 3B model on CPU ran out of output tokens, so the service returned a clean 502. A stronger model is needed for full answers. |

Free tiers with small token-per-minute limits (Groq allows 8K) cannot fit one full draft prompt. Add `PIPELINE_FILE=config/examples/pipeline.small.yaml` to `.env` for fewer retrieved chunks and shorter outputs.

After changing models, run `optimize` (below) to pick the model per step again. Without `config/selected.yaml`, every step uses the models in config order: the first one with a key, then the others as fallbacks. Model ids in an old `selected.yaml` that are no longer in `models.yaml` are skipped.

### Environment variables

| Variable | Default | Meaning |
|---|---|---|
| `TOTAL_BUDGET_USD` | 5.00 | Total the process may spend. A call that could cross it is refused before it is made. |
| `PER_REQUEST_CAP_USD` | 0.50 | Cap per `/v1/plan` request. The request's `max_cost_usd` can only lower it. It must cover one worst case call of the priciest selected model. |
| `LLM_TIMEOUT_S` | 30 | Timeout per model call (a model's `timeout_s` overrides it). |
| `MAX_RETRIES` | 3 | Retries per model on 429, 5xx and timeouts, before falling back to the next model. |
| `RATE_LIMIT_WAIT_S` | 120 | Longest a call waits for a model's RPM/TPM window before falling back. |
| `CIRCUIT_FAILURES` | 3 | Failures in a row (429, 5xx, timeouts), counted across all requests, that open a model's circuit. |
| `CIRCUIT_COOLDOWN_S` | 60 | How long an open circuit skips the model (or its `Retry-After`, if longer). |
| `AS_OF_DATE` | today | Answer with the rules in force on this date (YYYY-MM-DD). |

## Commands

```bash
docker compose up                                        # the service on :8000
docker compose run --rm planner python -m optimize --eval eval/scenarios.jsonl --min-quality 0.8 --budget-usd 5
docker compose run --rm planner python -m eval.run      # evaluation -> reports/eval.csv
docker compose run --rm planner pytest                  # server tests (unit, integration, load)
pip install ./client && pytest client/tests             # client library tests
```

`optimize` writes `config/selected.yaml` (model per step, fallbacks, metrics) and `reports/optimize.csv` (every combination tried). `eval.run` writes `reports/eval.csv` and the full answers to `reports/eval_answers.jsonl` (named after `--out`). Useful flags: `eval.run --only S01,S03`, `--held-out`, `--judge <model id>`.

## API

`POST /v1/plan`

```json
{"scenario": "...", "max_cost_usd": 0.05}
```

`scenario` is 10 to 5,000 characters. `max_cost_usd` is optional and must be above 0. The answer:

```json
{
  "plan": [{"step": "...", "why": "...", "citations": [{"document": "05_...pdf", "page": 7, "quote": "..."}]}],
  "not_allowed": [{"what": "...", "alternative": "...", "citations": [...]}],
  "open_questions": [{"question": "...", "why_unclear": "..."}],
  "usage": {"cost_usd": 0.0123, "input_tokens": 0, "output_tokens": 0, "latency_ms": 0,
            "models": [{"step": "draft", "model": "..."}]}
}
```

Pages are 1-based PDF page indexes, not the page numbers printed on the paper. The two Word documents (06 and 07) have no pages, so their citations carry `"page": null`.

Every error has the body `{"error": {"type": "...", "message": "..."}}`:

| type | HTTP | When |
|---|---|---|
| `invalid_request` | 422 | Bad or missing input, unknown route (404) |
| `budget_exceeded` | 402 | A call would cross the request cap or the total budget. No money is spent. |
| `rate_limited` | 429 | Every usable model stayed rate limited |
| `upstream_timeout` | 504 | Every model timed out after retries and fallback |
| `upstream_error` | 502 | Every provider failed, or the draft was not valid JSON twice |
| `service_unavailable` | 503 | Index missing, bad `models.yaml`, or no model has its key |
| `internal_error` | 500 | A bug. Details are only in the server log. |

`GET /health` returns `{"status": "ok"}`, or `"degraded"` with the startup problem.

## Client library

```bash
pip install ./client
```

```python
from compliance_planner_client import BudgetExceededError, PlannerClient

with PlannerClient("http://localhost:8000") as client:
    try:
        result = client.plan("A broker wants to offer its retail clients API trading.")
        for step in result.plan:
            print(step.step, [(c.document, c.page) for c in step.citations])
    except BudgetExceededError as e:
        print("too expensive:", e.message)
```

```python
import asyncio

from compliance_planner_client import AsyncPlannerClient

async def main():
    async with AsyncPlannerClient() as client:
        result = await client.plan("A broker wants to offer its retail clients API trading.")
        print(result.plan)

asyncio.run(main())
```

Exceptions: `InvalidRequestError`, `BudgetExceededError`, `RateLimitedError`, `PlannerTimeoutError`, `PlannerConnectionError`, `ServerError`, all subclasses of `PlannerError` with `.status` and `.type`. The client retries only what can succeed later (429, 502, 503, 504 and network errors) with backoff, and never retries budget or validation errors, because each retry of `/v1/plan` costs money.

## How it works

```
documents/ -> ingest (extract, OCR hidden lines, strip redline deletions, clean, chunk by clause) -> index (BM25 + embeddings)

POST /v1/plan -> 1 understand (LLM, cheap) -> 2 retrieve (no LLM) -> 3 draft (LLM) -> 4 verify (code + LLM)
                       every LLM call goes through one gateway: budget -> rate limit -> call -> retry/fallback -> settle
```

1. **Understand** turns the scenario into actors, activities and search queries covering each party's obligations.
2. **Retrieve** runs BM25 and embedding search (BAAI/bge-small-en-v1.5, local) for the scenario and every query, merges them with Reciprocal Rank Fusion, then reranks the fused hits with MiniLM and keeps the top 12 chunks. Chunks from documents that are superseded or not yet issued on `AS_OF_DATE` are never offered to the model. Doc 16 (a tracked-changes draft) ranks at half weight.
3. **Draft** writes plan, not allowed and open questions as JSON from the numbered sources only, each item citing a source id and an exact quote. Each source shows its document, date, status and a note on what later documents changed. Invalid JSON gets one repair attempt, then a clean 502.
4. **Verify** locates the excerpt on the cited page, allowing fuzzy matches for OCR noise and looking elsewhere in the same document if needed. The quote comes from the extracted page text. A cheap model checks whether that wording supports the claim. Items without a citation the verifier confirms become open questions.

### Which rule is in force

`data/supersession.yaml` is a hand-checked map of every document: its type, date, status, what replaced it and what later documents changed in it. It is data, not prompt text, so it is easy to change. Doc 10 is replaced by doc 11, doc 13 by doc 14. Docs 01, 03, 04, 05 and 06 are amended in part, and the note for each is shown to the model with every chunk from that document. The authority order is SEBI regulation, then SEBI circular, then NSE circular, then NSE FAQ, and within a level the newest wins.

### Document traps handled at ingest

* Doc 03 draws some sentences as tiny images stretched over a text line, so plain extraction drops them (clauses A.1, B.3, C.3, C.4, I.h). Those strips are found by shape, OCR'd one line at a time and spliced back in place. The same trick hides 82 lines in doc 10.
* Doc 16 is a redline. Struck-out text is drawn with a line through the middle of the words, so those spans are dropped and only the new wording is indexed.
* Docs 13 and 14 quote old wording in footnotes ("Prior to its substitution, it read as..."). The old wording is removed and the amendment note is kept.
* Letterheads, page footers and page numbers are removed. A chunk never crosses a page, so its page number is exact.

### Reliability and cost

* **Rate limits.** Each model has two sliding 60-second windows, one for requests and one for tokens, with a 5% safety margin. A call waits for room instead of breaking the limit, and falls back to the next model if waiting would take longer than `RATE_LIMIT_WAIT_S`. The service runs as one process (one uvicorn worker) so the windows see every call.
* **Retries and fallback.** 429, 5xx and timeouts are retried with exponential backoff and jitter (`Retry-After` is respected), then the next model in the step's fallback list is tried.
* **Circuit breaker.** After `CIRCUIT_FAILURES` failures in a row, counted across all requests, a model is skipped for `CIRCUIT_COOLDOWN_S`: requests already on their way move to the fallback at their next attempt, new ones put it last. One success closes it again.
* **Budgets.** Before each call the worst case cost (input counted as its UTF-8 byte length, a hard upper bound on tokens, plus `max_tokens` output) is reserved against both the request cap and the total budget, under one lock. If either would be crossed the call is refused before any money is spent. After the call the real cost is booked. A call that timed out is booked at its worst case, because the provider may have billed it.

## Evaluation

`eval/scenarios.jsonl` has 23 scenarios with the key points a correct answer must contain, and the document and page each point comes from (checked by hand against the PDFs). 10 contain something not allowed, 3 are not settled by the documents, 6 involve an older document that was amended or replaced, and 4 are held out (never used while tuning prompts or by `optimize`).

| Metric | How it is measured |
|---|---|
| Accuracy | A fixed judge model decides for each key point whether the answer states it in the right section. A covered point scores 1 if the answer also cites an expected document within one page, else 0.5. Each forbidden statement, and each citation of a superseded document, costs one point. |
| Hallucination rate | Share of plan and not allowed items without a supporting citation, re-checked on the final answer, independent of the pipeline's own verifier: the quote must be found on the cited page by code and the judge must agree it supports the claim. |
| Cost per answer | Real token usage times the configured prices, from the gateway's records, including retries and fallbacks. Judge calls are not included. |
| Latency | End to end time of the pipeline per request, reported as p50 and p95. |
| Quality | accuracy x (1 - hallucination rate). This is what `--min-quality` compares against. |

The judge is the priciest model with a key unless `--judge` says otherwise, and the same judge is used for every comparison.

`reports/eval.csv` and `reports/eval_answers.jsonl` record the shipped pipeline on all 23 scenarios, using Opus 4.6 as judge and `AS_OF_DATE=2026-12-10`. The optimizer table in `reports/optimize.csv` comes from the earlier model search, which used the original retrieval and verifier.

| Run | Quality | Accuracy | Hallucination | Cost per answer | p50 / p95 | Held-out quality | Errors |
|---|---:|---:|---:|---:|---:|---:|---:|
| Shipped pipeline | 0.8906 | 0.8949 | 0.43% | $0.084484 | 27.283 s / 49.962 s | 0.875 | 0 |
| Opus at every step (`reports/eval_all_opus.csv`) | 0.8215 | 0.8275 | 0.85% | $0.103662 | 30.151 s / 52.161 s | 0.840275 | 0 |
| Earlier pipeline (`reports/eval_old_retrieval.csv`) | 0.8705 | 0.8826 | 1.29% | $0.075284 | 20.969 s / 34.687 s | 1.00 | 0 |

The all-Opus baseline used the shipped pipeline, the same 23 scenarios, and the same judge and cutoff date. The selected mix cost 18.5% less per answer and scored higher in this run.

With MiniLM, the revised search prompt and the stricter verifier, overall quality rose and hallucinations fell. Cost and latency increased. S23 fell to 0.5 because the answer missed the frequency limit on static IP changes. Nubra's S01 and S03 examples also scored 0.5 each, so coverage on multi-part scenarios remains a priority.

## How optimize searches

Eight models over three steps is 512 combinations. Testing them all is too expensive, so the search is greedy and budgeted:

1. Sort the models by blended price and start with the cheapest model on every step.
2. Screen a combination on 6 fixed scenarios. Only if it passes run the full tuning set.
3. If it fails, upgrade one step to the next pricier model: verify if hallucinations got through, understand if retrieval missed expected documents, otherwise draft.
4. Every call, judge included, goes through the gateway with the total budget set to `--budget-usd`. When the money runs out the search stops and writes the best result so far, marked `passed: false`.
5. Identical calls are cached, so changing only the draft model does not pay for understand again.
6. At the end the priciest model on every step is run once as the baseline for cost comparison.

Nothing in the code names a model, so a new `models.yaml` plus a re-run gives a new answer.

## Tests

```bash
docker compose run --rm planner pytest
pip install ./client && pytest client/tests
```

* `tests/unit`: chunking, cleaning, rate limiter math (fake clock), cost meter under 50 parallel reservations, retry and fallback, adapters, config validation, scoring, optimizer search.
* `tests/integration`: the full `/v1/plan` with a fake LLM provider: exact JSON shape, error format, an invented quote caught by the verifier, a superseded document never reaching the model.
* `tests/load`: 30 parallel requests with low fake rate limits (no window ever over the limit, cost and token totals exact), a total budget running out mid-load (never crossed, clean 402s), a provider down, a provider timing out, and every provider down (clean 502).

No test calls a real model.

## Troubleshooting

* **`/v1/plan` returns 503 naming a variable.** That key is missing from `.env`. Restart after adding it.
* **Many 429 or slow answers.** Your provider limits are lower than `limits` in `models.yaml`. Lower the numbers there.
* **`budget_exceeded` right away.** `PER_REQUEST_CAP_USD` or `max_cost_usd` is below one worst case call of the configured model.
* **Running without Docker.** Python 3.11, `pip install -r requirements.txt`, install Tesseract, then `python -m ingest.build_index` and `uvicorn app.api:app`.

## Write-up

`docs/writeup.md` is the source of the 2-page write-up. `python docs/make_pdf.py` renders it to `docs/writeup.pdf` with headless Chrome or Edge (needs `pip install markdown`).
