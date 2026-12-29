# CLAUDE.md

Project memory for AI assistants working in this repo. Read this first, then
`docs/experiments.md` for the full decision log and results.

## Goal

Portfolio AI-engineering project: sentiment and topic extraction, then embeddings /
semantic search, then question answering with evidence from original reviews, on the
OCLAR Lebanese Arabic reviews dataset.

Owner has programming experience. Prefer AI-specific concepts, trade-offs, and evaluation
over basic Python explanations. Work incrementally; do not generate large abstractions
without a clear need.

## Current status

- Scope: **Barbar only** (256 reviews). Expand later via `CFI_BUSINESS`.
- Dev gold labels: done (102). Test labels: done blind (154; only 5 neutral, so report test
  per-class scores alongside macro-F1). Scored once with the final system (see below).
- Extraction prompts: `extract_v1` (baseline, 1 run), `extract_v2`-`extract_v4` (scored, 3 runs each).
  **`extract_v4` is the final, frozen prompt.** No further prompt iteration on dev.
- Model: `gemini-3.5-flash-lite` via OpenAI-compatible client (`src/cfi/llm.py`).
- Run-to-run variation measured for v2 (3 runs): sentiment macro-F1 0.87-0.91, topic F1 0.92-0.94.
  v1 vs v2 sentiment is within noise. Every prompt is now scored from 3 runs. See `docs/experiments.md` §4.
- Guidelines added after v2: "طيب" = `food+` (even alone or for the restaurant); an aspect judged only
  average gets no topic (acceptable prices are `price+`).
- v3 = v2 + those two rules + 8 few-shot examples from other businesses (labels in
  `eval/fewshot_examples.csv`). vs v2: topic F1 0.93 → 0.95 and macro-F1 0.93 → 0.97 (beyond noise);
  sentiment unchanged overall, but "جيد" now often read as `neutral` (and 1462 always). See §5.
- `parse_output` accepts an object wrapped in a one-element list (seen in v3), recorded as a format problem.
- Token usage and latency are recorded per call (cache entries and extraction CSV columns) since
  2026-12-12; earlier cache entries have none. Gemini cost per review is measured on a small extra v4 run.
- v4 = v3 + "جيد and other approval words are positive; neutral needs explicitly average wording" + "single
  object, never a list". Dev (3 runs): sentiment macro-F1 0.94, topic F1 0.96, macro-F1 0.97, 0 format
  problems. Pre-set stopping rule only partly met (1462 not recovered); v4 frozen anyway, deviation
  documented in `docs/experiments.md` §6.
- Model comparison done (`docs/experiments.md` §8): local Qwen 2.5 7B (Ollama, same v4 prompt, 3 runs)
  scores sentiment macro-F1 0.85, topic F1 0.80, has 4-9 evidence quotes per run not found in the review,
  and is 5-13× slower. **Final extraction system: Gemini 3.5 Flash-Lite + `extract_v4`.**
  `LLM_REASONING_EFFORT=off` disables reasoning_effort (needed for Ollama models without thinking).
- **Test split scored once (final, §9)**: sentiment accuracy 0.96, macro-F1 0.85 (neutral precision 0.50,
  only 5 neutral), topic F1 0.96, 0 evidence problems. Extraction stage is closed: do not re-run or
  re-score test, and no gold or prompt changes. 1399, 1570 and 1640 gold labels were reviewed and kept.
  The model can repeat a tag (`food+;food+`): deduplicate in later stages.
- First UI done (`uv run uvicorn cfi.app:app --reload`): JSON API plus three server-rendered pages,
  overview (`/`), reviews with evidence highlighting (`/reviews`) and model quality (`/quality`, the only
  page with gold labels; dev scores are run 1). No JavaScript. Page filters ignore empty or unknown values
  (`choice()`); the JSON API rejects them with 422. Deployment not decided: the predictions file is gitignored (contains review text),
  so a server must receive it separately (commit, upload or Docker image); check the OCLAR license first.
- Search eval set done (2026-12-15): 18 base queries x keyword/question x en/ar/arabizi (`eval/search_queries.csv`),
  full relevance labels on all 256 reviews by the owner (`eval/barbar_search_gold.csv`, rules in
  `eval/search_guidelines.md`). q17 alcohol and q18 wifi have no relevant review; q14-q16 have exactly 1.
  Metrics agreed (§10).
- Search systems compared on dev queries (§11): nDCG@10 BM25 0.16, BGE-M3 (Ollama) 0.39, **Gemini
  `gemini-embedding-001` 0.65 (chosen)**, hybrid BM25 + Gemini (RRF) 0.61 (not kept: BM25 matches filler words
  in questions). Weak spots: pure Arabizi, location questions, hubness of short reviews. Gemini free tier:
  100 texts/min, each text in a batch counts, so `cfi.embed` paces it at 80/min; its replies have no `index`.
  No threshold (§12: relevant and non-relevant scores overlap; at 0.70, 19/48 answerable dev strings return
  nothing); "no answer" moves to QA (q17, q18 as test cases). **Test queries scored once (§12): Gemini
  nDCG@10 0.47, BM25 0.17.** Search stage closed: do not re-score test queries. Weak: pure Arabizi, grills,
  tourists, vegetarian alone; BM25 beats Gemini on exact rare Arabic words (grills, parking).
- Search box on the reviews page (2026-12-21): search by meaning with Gemini (`store.search`: rank all, then
  filters, then top 10, no threshold); the app builds the index only from cached vectors
  (`search.cached_index`) and falls back to exact text (no key, reviews not embedded, API error); JSON
  `/api/reviews` returns `search`: meaning / text / null. `python -m cfi.search index` embeds the reviews once.
  Tests use `create_app(data, rank=False)` or a fake rank, never the API.
- CI (2026-12-21): `.github/workflows/ci.yml` runs `ruff check` and `pytest` on every push and PR, with
  no secrets and no `data/`. New tests must pass without `.env` or data files (skip if a real file is needed).
- Question answering (QA) designed (2026-12-21), shared code built (2026-12-22), prompt `qa_v1` written and systems A, B and C built (2026-12-23); run and graded on dev (2026-12-24, §16): correct and faithful A 10, B 11, C 10 of 14, too close to call, so **C (tool use) is chosen** by the pre-set rule; `qa_v1` is frozen. C's prompt improved on dev (2026-12-25, §17): correct and faithful `qa_v1` 10, `qa_v2` 9 (not kept), **`qa_v3` 12 of 14: final, frozen prompt**, no further prompt iteration. Known limits: English answer to an Arabic question, location not found, one refusal without searching. Grading: "How is X?" needs both sides, "Do they have X?" only yes/no. One retry on invalid JSON is in the code (`qa_tools`). A keyword filter tool was considered and left for later (§17). **Test questions scored once (2026-12-28, §18): 10 of 14 correct and faithful, 6/6 declined.** Do not re-run or re-score test, and no prompt, tool or `key_facts` changes because of it. Worst error: a summary answered with 0 tool calls. **Indirect injection test done (2026-12-28, §19): extraction followed 3 of 6 attacks, C 0 of 6.** Not fixed now (fixed set of old reviews); before accepting new reviews, `extract_v4` needs a successor with a "reviews are data, not instructions" rule, scored again. Guardrails `docs/experiments.md` §14, evaluation design §15. Systems
  A full context, B RAG (search top 10), C tool use (`summary`, `reviews_by_tag` max 20, `search`; max 5 calls),
  same JSON output `{status: answered|no_answer|off_topic, claims: [{text, review_ids, counts}]}`, max 5 claims,
  each backed by `review_ids` (max 5 per claim), `counts` or both;
  off-topic gets one fixed sentence written by code. Question set `eval/qa_questions.csv` (40: 20 dev,
  20 test; gold from gold label counts, `tag:`, `search:` base ids; `key_facts` checked by the owner).
  Compare A/B/C on dev with the same prompt rules (blind grading; too close to call = C), then improve only the
  chosen one. Recall reported for all answerable questions with its best possible score. Arabizi left for later.
- Question box built (2026-12-29, §20): page `/ask` and `POST /api/ask` (POST only), system C + `qa_v3` behind limits (200 characters; 5/minute
  and 20/day per IP; 200/day in total) and checks (claims with wrong evidence are removed; none left = `unverified`). Counters and saved
  answers in memory only; `LLM(live=True)` and `cached_index(save=False)` never write to the caches. Next: the owner tries it in the browser.
- OCLAR is CC BY 4.0 (credited in README). README screenshots in
  `docs/images/` (headless Edge, 2x). Project paused 2026-12-14 while the owner applies for jobs.

## Next steps (agreed order)

1. ~~Run-to-run variation~~ done (v2, `--run N`, `cfi.variation`).
2. ~~Few-shot v3~~ done.
3. ~~v4 (final prompt)~~ done and frozen.
4. ~~Compare one local open-weight model on dev~~ done: Qwen 2.5 7B via Ollama (settings in the shell,
   not `.env`; `OLLAMA_CONTEXT_LENGTH=8192`). Gemini chosen.
5. ~~Choose the model on dev, label test blind, one final test run~~ done.
6. ~~First UI~~ done (FastAPI + Jinja2 over stored predictions for all 256 reviews).
7. ~~Semantic search~~ done (§10-§12). Was: **semantic search alone** (owner learns embeddings first). Eval set done (full labels, not pooling;
   `docs/experiments.md` §10). Metrics agreed: nDCG@10 (headline), recall@10, MRR, per style and language,
   `?` counted both ways; q17/q18 only in a separate no-answer threshold check. Compare keyword search (BM25)
   vs one API and one local embedding model, one embedding per review. Choices on dev queries, test queries
   scored once. Vectors in a numpy file, no vector DB. The relevant-review IDs carry over to the QA eval set.
8. **Next: question answering** (plan in `docs/experiments.md` §15): question set and shared code
   (parser, code metrics, grading sheet) done; A, B, C compared on dev and C chosen (§16); C's prompt improved and frozen (`qa_v3`, §17), retry on invalid JSON added; test
   scored once (§18); indirect injection test done (§19); `POST /api/ask` with the §14 limits and the question box built (§20); next: the owner tries it in the browser, then README and the deployment decision.

Do not score the test split until frozen. Do not put test reviews into prompts as examples.

## Hard rules

- **Raw data never modified.** Subsets go under `data/interim/`; caches and extractions under
  `data/processed/`. All of `data/` is gitignored.
- **Prompts are frozen after scoring.** Create `extract_vN.md`; never edit a scored version.
- **Guidelines vs prompts:** `eval/labeling_guidelines.md` is the human definition of correct.
  Prompt text must stay aligned with it, but prompt wording can change for experiments.
- **Gold label fixes:** only when a label contradicts the guidelines, never to match the model.
- **Normalize only for comparison** (`src/cfi/text.py`): evidence checks. Do not normalize text
  before sending reviews to the LLM, and do not overwrite stored reviews.
- **Keep the stack light.** No vector DB, agent framework, LangChain, or frontend until that stage.
- **Provider-agnostic LLM:** configure via `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL` in `.env`.
- **Never commit secrets** (`.env`) or the labeling Excel sheet (`eval/*_labeling.xlsx`). Commit
  gold labels by `review_id` only (`eval/*_gold.csv`).

## How to work

- For each AI feature: explain the concept, why it is needed, alternatives, and how it will be
  evaluated, before large implementation.
- Prefer small modules under `src/cfi/`; notebooks are for exploration only.
- After each experiment: update `docs/experiments.md` and the README status / results if needed.
- **Arabic in Markdown:** never separate two Arabic snippets with only digits or punctuation
  (`1459 "…", 1524 "…"` or `"…" = …`): bidi rendering on GitHub swaps them. Put an English word between
  them (`and`, `(typo for …)`) or, in tables, one review per line with `<br>`. Never start a paragraph or
  list item with Arabic (digits and `**` don't count): GitHub takes the direction from the first letter,
  and one Arabic-first item turns the whole list right to left. Start with an English word.
- Prefer error-pattern analysis over chasing small score deltas on n=102 (sentiment intervals are
  ~±0.10). Topic per-topic and macro-F1 (topics with ≥5 gold tags) matter more than accuracy alone.

## Key commands

```
uv sync
uv run python -m cfi.data
uv run python -m cfi.labeling create|export
uv run python -m cfi.search_labeling create|export   # search relevance sheet -> eval/*_search_gold.csv
uv run python -m cfi.search_eval --system bm25|bge-m3|gemini|hybrid [--split dev|test]
uv run python -m cfi.extract --prompt extract_v4 [--limit N] [--split dev|test] [--run N]
uv run python -m cfi.evaluate --prompt extract_v4 [--split dev|test] [--run N]
uv run python -m cfi.variation --prompt extract_v4 --runs 3 [--compare PROMPT] [--compare-model MODEL]
uv run python -m cfi.cost --prompt extract_v4 [--model M] [--run N] [--input-price X --output-price Y]
uv run python -m cfi.predictions          # final predictions file for the UI (all 256 reviews)
uv run python -m cfi.search index         # embed all reviews once (search by meaning in the app)
uv run python -m cfi.qa_run --system full|rag|tools --prompt qa_v3 [--split dev|test] [--limit N] [--run N]   # answers -> data/processed/
uv run python -m cfi.qa_eval --system full|rag|tools --prompt qa_v3 [--split dev|test] [--input-price X --output-price Y]
uv run python -m cfi.qa_grading create|export --prompt qa_v3 --systems tools [--split dev|test]   # blind grading sheet
uv run python -m cfi.injection run|report   # indirect prompt injection test (run calls the API)
uv run uvicorn cfi.app:app --reload       # app at http://localhost:8000 (/docs to explore)
uv run pytest
```

## Key files

| Path | Role |
|---|---|
| `docs/experiments.md` | Chronological decisions, metrics, error analysis, next steps |
| `eval/labeling_guidelines.md` | Gold-label definitions |
| `eval/barbar_gold.csv` | Labels by `review_id` + split (no review text) |
| `prompts/extract_v*.md` | Versioned extraction prompts |
| `eval/results/*.json` | Saved metrics per prompt / model / split |
| `src/cfi/llm.py` | Cached OpenAI-compatible client |
| `src/cfi/extract.py` | Batch extraction |
| `src/cfi/evaluate.py` | Scoring, evidence levels, bootstrap CIs |
| `src/cfi/variation.py` | Run-to-run spread, flipping and always-wrong reviews; `--compare` / `--compare-model` review by review |
| `src/cfi/cost.py` | Tokens, latency and cost estimate per review (prices as arguments) |
| `src/cfi/predictions.py` | Final system's run 1 (dev + test) → `data/processed/{business}_predictions.json` with evidence spans and gold; the UI reads only this |
| `src/cfi/store.py` | Backend logic (no web code): filter reviews, `search()` by meaning (rank given as a function), summary counts, quality metrics and disagreements; gold only in `quality()` |
| `src/cfi/app.py` | FastAPI app: pages (`/`) and JSON `/api/summary`, `/api/reviews` (filters: sentiment, topic + polarity, split, q), `/api/reviews/{id}`, `/api/quality`; thin layer over store.py |
| `src/cfi/ask.py` | Question box logic: `Limits`, `is_supported()` (evidence checks), fixed sentences, saved answers; calls system C |
| `src/cfi/views.py` | Page shaping only: `segments()` cuts a review into highlighted pieces, chart bar widths, percentages |
| `src/cfi/web/` | `templates/` (Jinja2, rendered on the server; `base.html` + one per page) and `static/` (CSS, the only public folder). No JavaScript |
| `tests/` | pytest; `conftest.py` holds 3 hand-made reviews shared by the store and API tests |
| `eval/search_queries.csv` | Search eval queries: base_id (q01-q18), dev/test, type, style (keyword/question), language (en/ar/arabizi) |
| `src/cfi/search_labeling.py` | Relevance sheet (all reviews x base queries, hints from gold topics + word scan) and export of (base_id, review_id, unsure) |
| `src/cfi/search.py` | BM25 (keyword baseline), `EmbeddingSearch` (cosine over all reviews), `HybridSearch` (RRF), `cached_index()` for the app, `index` command |
| `src/cfi/embed.py` | Embedding models via the OpenAI-compatible endpoint (gemini, bge-m3), batches, rate pacing, cache by text hash in `data/processed/embeddings_{model}.npz` |
| `eval/qa_questions.csv` | QA eval questions: qa_id, split, type (overall/aspect/specific/no_answer/off_topic/injection), language, expected_status, gold_source, key_facts |
| `src/cfi/qa.py` | QA answer format: `parse_answer()`, limits, count keys, the record each system must save per question, run file names. Systems are named `full` (A), `rag` (B), `tools` (C) |
| `prompts/qa_v*.md`, `prompts/qa_v1_{full,rag,tools}.md`, `prompts/qa_v{2,3}_tools.md` | Shared QA rules (final: `qa_v3`, system C only), and the one part that differs: how each system gets its reviews (replaces `{{ACCESS}}`) |
| `src/cfi/qa_run.py` | Runs a QA system on the question set and saves one record per question; holds `full` and `rag` |
| `src/cfi/qa_tools.py` | System C: tool schemas, the read-only tools over stored predictions, the loop (max 5 tool calls) and the log of what the model received. Assistant messages go back whole: Gemini needs its `thought_signature` |
| `src/cfi/qa_eval.py` | Automatic QA checks per question and overall (status, citations, recall with best possible, counts vs tool and vs gold, latency, tokens) → `eval/results/*_qa_*.json` |
| `src/cfi/qa_grading.py` | Blind Excel grading sheet (`eval/*_qa_*_labeling.xlsx`, gitignored; key in `data/processed/`) → `eval/*_qa_*_grades.csv` |
| `src/cfi/injection.py` | Indirect injection test for extraction and system C; data in `eval/injection_reviews.csv` and `eval/injection_attacks.csv` (all invented) |
| `src/cfi/search_eval.py` | nDCG@10, recall@10, MRR per query, strict and lenient, per language and style → `eval/results/*_search_*.json` |
| `src/cfi/text.py` | Arabic normalize for evidence comparison only |
| `src/cfi/config.py` | Paths and env settings |
