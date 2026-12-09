# Compliance Planner: write-up

Ujjwal Sharma. All numbers below come from `reports/` in the repo or from the live runs described in section 5.

## 1. Pipeline, and how documents are prepared and found

**Ingest (offline, at image build).** PyMuPDF extracts text page by page, and the Word files (06, 07) are read with python-docx and cited with `page: null`. Reading the files closely turned up three traps. Doc 03 draws some sentences as tiny images stretched over a text line, so plain extraction drops them. I find those strips by shape, OCR them one line at a time with Tesseract and splice the text back in place. That recovered 8 lines in doc 03, including clause C.4 (tech-savvy also covers algos "developed through third parties"), which conflicts with doc 12, and 82 lines in doc 10. Doc 16 is a redline, so spans with a strike line through their middle are dropped. Docs 13 and 14 quote old wording in footnotes, which is removed. Pages are split at clause numbers into 1,098 chunks that never cross a page, so every chunk has an exact page.

**Which rule is in force** lives in `data/supersession.yaml`, checked by hand: type, date, status, what replaced each document, and notes per document or per page. Status is computed from `AS_OF_DATE`, and superseded documents (10, 13) are never offered to the model.

**Steps.** (1) *Understand*: a cheap model turns the scenario into 4 to 6 search queries. (2) *Retrieve*, no LLM: BM25 plus local bge-small embeddings, merged with Reciprocal Rank Fusion, top 12 current chunks. (3) *Draft*: a strong model writes plan, not allowed and open questions as JSON, citing source ids with exact quotes. (4) *Verify*: code checks each quote is really on the cited page (fuzzy, fixes the page if needed), then a cheap model judges whether it supports the claim. Items left without support become open questions. Splitting the work this way means only the draft needs a strong model, retrieval is free and repeatable, and a citation cannot be invented past the code check.

## 2. How the model search works

Eight Bedrock models (gpt-oss 20B and 120B, DeepSeek V3.2, Claude Haiku 4.5, Sonnet 4.6 and Opus 4.6, Kimi K3 and K3.1) over three steps make 512 combinations. The search starts with the cheapest model everywhere and screens each combination on 6 fixed scenarios. Only a combination that passes runs the 19 tuning scenarios (4 more are held out). A failing one upgrades one step to the next pricier model: verify if hallucinations got through, understand if retrieval missed expected documents, otherwise draft. A model that errors on a step is skipped. Every call, judge included, goes through the gateway with the total budget set to `--budget-usd`, and identical calls are cached. Quality is accuracy x (1 - hallucination rate), scored by a fixed judge (Opus 4.6). With `--min-quality 0.8 --budget-usd 5` it tried 12 combinations, spent $4.57 and passed:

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

The same code also ran live on Groq with only a different `models.yaml`. Example configs for direct OpenAI and Anthropic ship in `config/examples/`, but both accounts had no credit. The Anthropic adapter was instead run live against a local Ollama server that speaks the Anthropic Messages API: requests were accepted and replies parsed, though a 3B model on CPU was too weak to finish a full plan. One finding I did not expect: Opus drafts more claims, and a weak verifier lets more bad ones through (26.7%), so the best draft model only won once the verifier was upgraded too.

## 3. Cost per answer before and after

On all 23 scenarios the selected combination scores quality 0.871 (accuracy 0.883, hallucination 1.3%, p50 21.0 s, p95 34.7 s) at **$0.075 per answer**. The 4 held-out scenarios score 1.00. Opus on every step cost **$0.106 per answer** (quality 0.730 on 19 scenarios, measured before I fixed a draft truncation bug, so that quality is understated). The optimised setup is **29% cheaper**. The saving comes from understand and verify: they are short, structured tasks that gpt-oss-20b ($0.07 per million input tokens) and Haiku do well, so only the draft pays Opus prices. The other direction matters too. The cheapest model everywhere costs $0.0008 but scores 0.51 to 0.54 (two runs, so eval noise is about 0.03), well under the bar. I could not repeat the all-Opus run after the fixes because Opus hit its Bedrock daily token quota (section 5).

## 4. One wrong answer, how I caught it, what I changed

Asked whether a research analyst must keep call recordings with institutional investor clients (S08), the system said yes, for fee-paying clients, citing doc 15 page 97. The quote was real, so the verifier passed it. But doc 15 (RA master circular, Feb 2026) was overtaken on this point by the RA Regulations amendment in doc 14 (w.e.f. 09-11-2026): "the requirement to maintain call recordings of communications with clients which are institutional investors shall not be mandatory". The eval caught it: accuracy 0 on S08 and a 33% hallucination rate. The lesson is that a verifier proves a quote exists, not that it is still the rule. I added page-level notes to the supersession map, so chunks from doc 15 pages 96 and 97 reach the model with a note that doc 14 prevails. S08 now scores 1.0. A similar case (S13) put a guess into not allowed, and a prompt rule now sends guesses to open questions.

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
