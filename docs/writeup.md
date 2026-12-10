# Compliance Planner: write-up

Ujjwal Sharma. All numbers below come from `reports/` in the repo or from the live runs described in section 5.

## 1. Pipeline, and how documents are prepared and found

**Ingest (offline, at image build).** PyMuPDF extracts text page by page, and the Word files (06, 07) are read with python-docx and cited with `page: null`. Reading the files closely turned up three traps. Doc 03 draws some sentences as tiny images stretched over a text line, so plain extraction drops them. I find those strips by shape, OCR them one line at a time with Tesseract and splice the text back in place. That recovered 8 lines in doc 03, including clause C.4 (tech-savvy also covers algos "developed through third parties"), which conflicts with doc 12, and 82 lines in doc 10. Doc 16 is a redline, so spans with a strike line through their middle are dropped. Docs 13 and 14 quote old wording in footnotes, which is removed. Pages are split at clause numbers into 1,098 chunks that never cross a page, so every chunk has an exact page.

**Which rule is in force** lives in `data/supersession.yaml`, checked by hand: type, date, status, what replaced each document, and notes per document or per page. Status is computed from `AS_OF_DATE`, and superseded documents (10, 13) are never offered to the model.

**Steps.** (1) *Understand*: a cheap model writes search queries for each party's obligations. (2) *Retrieve*: BM25 and local bge-small embeddings are merged with Reciprocal Rank Fusion, then MiniLM reranks the results and the top 12 current chunks go to the draft. (3) *Draft*: a strong model proposes a plan, prohibitions and alternatives, and open questions as JSON. (4) *Verify*: code finds and quotes the actual passage, using fuzzy matching to locate it through OCR noise. A cheap model checks whether the passage supports the claim. A claim with no confirmed citation becomes an open question. Splitting the tasks keeps search local and saves the strongest model for drafting.

## 2. How the model search works

Eight Bedrock models over three steps make 512 combinations. The search starts with the cheapest model everywhere and screens each combination on 6 fixed scenarios. Only a passing combination runs on all 19 tuning scenarios. A failing combination upgrades the verifier if hallucinations got through, the query model if retrieval missed expected documents, or the draft model otherwise. The gateway enforces the search budget across every call, including the Opus 4.6 judge, and caches repeated calls. Quality is accuracy x (1 - hallucination rate). The search used the earlier retrieval and verifier. With `--min-quality 0.8 --budget-usd 5` it tried 12 combinations and spent $4.5677.

| understand | draft | verify | run | quality | halluc. | $ / answer |
|---|---|---|---|---|---|---|
| gpt-oss-20b | gpt-oss-20b | gpt-oss-20b | sample | 0.392 | 20.0% | 0.0008 |
| gpt-oss-20b | gpt-oss-120b | gpt-oss-120b | sample | 0.616 | 4.5% | 0.0018 |
| gpt-oss-20b | Haiku 4.5 | gpt-oss-120b | sample | 0.744 | 0.0% | 0.0143 |
| gpt-oss-20b | Sonnet 4.6 | gpt-oss-120b | sample | 0.772 | 0.0% | 0.0503 |
| gpt-oss-20b | Kimi K3 | gpt-oss-120b | sample | 0.744 | 8.3% | 0.0169 |
| gpt-oss-20b | Opus 4.6 | gpt-oss-120b | sample | 0.667 | 26.7% | 0.0654 |
| gpt-oss-20b | Opus 4.6 | Haiku 4.5 | sample | 0.833 | 1.7% | 0.0698 |
| **gpt-oss-20b** | **Opus 4.6** | **Haiku 4.5** | **full, 19** | **0.849** | **1.2%** | **0.0753** |

The same code ran live on Groq using the example model and small-pipeline configs. Example configs for direct OpenAI and Anthropic ship in `config/examples/`. Both accounts had no credit, so I tested the Anthropic adapter against Ollama's Messages API. It returned valid replies, though the 3B CPU model ran out of output tokens on a full plan. Opus also needed a stronger verifier. With gpt-oss-120b verifying, 26.7% of claims lacked support on the screening sample.

## 3. Cost per answer before and after

The shipped pipeline ran all 23 scenarios without errors. It scored **0.8906 quality** (0.8949 accuracy, 0.43% hallucination, p50 27.283 s, p95 49.962 s) at **$0.084484 per answer**. The earlier pipeline scored 0.8705 at $0.075284 per answer, with p50 20.969 s. Overall quality rose, while held-out quality fell from 1.00 to 0.875. The final run used the same Opus judge and the rules in force on December 10, 2026.

Opus at every step cost **$0.103662 per answer** and scored 0.8215 on the same 23 scenarios, with the same judge, rules and pipeline. Both runs finished without errors. The selected mix cut cost per answer by **18.5%** by using gpt-oss-20b for search queries and Haiku for citation verification. Only drafting pays Opus prices. The cheapest setup cost $0.000746 to $0.000793 per answer and scored 0.5127 to 0.5419 across two earlier runs.

## 4. One wrong answer, how I caught it, what I changed

Asked whether a research analyst must keep call recordings with institutional investor clients (S08), the system said yes, citing doc 15 page 97. The quote was real, so the verifier passed it. The newer RA Regulations amendment in doc 14 says call recording for institutional investor clients is optional. S08 scored zero accuracy with a 33% hallucination rate. I added supersession notes to doc 15 pages 96 and 97 so the draft sees which rule prevails. The follow-up run scored 1.0 on S08. In S13 the draft treated a guess as a prohibition, so I changed the prompt to send guesses to open questions.

## 5. What broke under parallel load or provider failure, and the fixes

* **Rate limit overshoot.** The 30-request load test found 11 calls in a 10-per-window limit. The limiter stamps a call when it grants the slot, but the provider counts it on arrival, so jitter let one extra in. Fix: windows are 5% longer than the provider's.
* **Overspend.** The same test intermittently spent $0.0308 on a $0.03 budget. Reservations used an estimate of input tokens (characters / 3), which is not an upper bound. Fix: reserve on UTF-8 bytes plus template overhead, which no tokenizer can exceed, and a test where the provider bills the maximum possible tokens.
* **A real provider failure.** Opus hit its Bedrock daily token quota mid-session. 25 live parallel requests all succeeded on the Kimi K3.1 fallback, but p50 latency was 203 s. Per-call logs showed why: rejected attempts kept their token reservation in our limiter, and 25 requests retrying a dead model overran its own 50 RPM window. Fixes: rejected calls free their reservation, and a circuit breaker opens after 3 failures in a row across all requests. Same test after each fix: p50 203 s, then 81 s, then **25 s** (wall time 286 s to 83 s).
* **Optimizer.** It first stopped after $0.70 of $5, because a per-request cap refusal was read as "total budget spent". Later, Kimi rejected the `temperature` field and its errors were scored as hallucinations, so the search upgraded the wrong step 14 times. Fixes: separate error types, per-model `temperature`, and skipping models that error.

## 6. Next week

1. **Correctness:** extend supersession notes to clause level for every amended document, and add a check that flags pairs of retrieved chunks that disagree, for human review.
2. **Evaluation:** run each configuration three times and report the spread, grow the held-out set, and measure how often the judge agrees with my own grading on a sample.
3. **Cost and latency:** test Sonnet as draft with the current prompt (0.772 on the sample at 28% less than Opus), stream the draft, and cache answers for repeated scenarios.
4. **Reliability:** treat "tokens per day" quota errors as long outages (open the circuit until the quota resets, not 60 s) and read each account's real Bedrock quotas into `models.yaml`.
