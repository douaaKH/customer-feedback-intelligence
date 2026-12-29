# Customer Feedback Intelligence

[![CI](https://github.com/douaaKH/customer-feedback-intelligence/actions/workflows/ci.yml/badge.svg)](https://github.com/douaaKH/customer-feedback-intelligence/actions/workflows/ci.yml)

AI-powered analysis of Lebanese Arabic customer reviews: LLM-based sentiment and topic
extraction with verbatim evidence, evaluated against hand labels on a blind test split, and served
in a small web app, plus multilingual semantic search (English, Arabic, Arabizi) evaluated the same way.
A question box answers questions about the reviews and cites the ones behind each sentence, using tool calling
(chosen after comparing it with full context and RAG).

Current scope: a single business (`Barbar`, 256 reviews), configurable via `CFI_BUSINESS`.

![Reviews page: service complaints, with the model's evidence highlighted in each review](docs/images/reviews.png)

*Reviews filtered to service complaints. Highlighted words are the evidence quoted by the model
(green praise, red complaint), each checked to appear word for word in the review.*

## Status

| Stage | Status |
|---|---|
| Data exploration | Done |
| Gold labels (hand-labeled, blind) | Done: dev (102 reviews) and test (154 reviews) |
| LLM sentiment and topic extraction | Done: prompt v4, Gemini chosen over local Qwen 2.5 7B, scored once on test |
| Web app: overview, review explorer with highlighted evidence, question box, model quality | Done (FastAPI, server-rendered) |
| Embeddings and semantic search | Done, in the reviews page's search box: evaluation set ([18 base queries](eval/search_queries.csv), each as a keyword and a question in English, Arabic and Arabizi; relevance labeled by hand on all 256 reviews, following [guidelines](eval/search_guidelines.md)). Gemini embeddings chosen on dev queries over local BGE-M3 and keyword search (BM25); hybrid tested and not kept. **Test: nDCG@10 0.47** (BM25 0.17), recall@10 0.38; weakest on pure Arabizi and on dishes named once in long reviews. No "nothing found" threshold: scores of relevant and other reviews overlap, so the question answering stage decides ([details](docs/experiments.md)) |
| Question answering with cited reviews | Done, in the app's Ask page: three systems compared on 20 dev questions with the same prompt rules: full context (all reviews in the prompt), RAG (top 10 reviews from semantic search) and tool calling (the model requests exact counts, reviews by topic or a search). Answers both correct and faithful to their citations: 10, 11 and 10 of 14, too close to call. **Tool calling chosen** by a rule set before the runs: it scales beyond a few hundred reviews. Its prompt was then improved in two rounds, from 10 to **12 of 14** answers correct and faithful on the same dev questions (the second version scored 9 and was not kept). Every cited ID was a review the model had really received, and all 6 unanswerable, off-topic and prompt injection questions were declined in every run. **Test: 10 of 14** correct and faithful on new questions (scored once): all 5 topic questions right, weaker on specific subjects such as grills. Known limits: some English answers to Arabic questions, and one summary written without reading any review. **Prompt injection hidden in reviews** (12 attacks on invented reviews, 3 runs each): question answering resisted all 6, but extraction followed 3 of 6, for example returning no topics. The app shows a fixed set of reviews, so this must be fixed before it accepts new ones ([questions](eval/qa_questions.csv), [details](docs/experiments.md)) |

Full reasoning, results, and error analysis for every iteration: [docs/experiments.md](docs/experiments.md).

## Approach

- **Gold labels instead of star ratings.** Ratings often contradict the text ("جيد" (good) appears
  with every rating from 1 to 5), so reviews were labeled by hand following written
  [guidelines](eval/labeling_guidelines.md), blind to ratings, with a fixed dev / test split.
- **Aspect-level extraction.** For each review, the LLM returns an overall sentiment plus the
  topics judged (food, price, service, speed, place, cleanliness, variety, other), each with a sign
  and a verbatim evidence quote that is checked against the review text.
- **Provider-agnostic, reproducible LLM calls.** One thin client over any OpenAI-compatible API
  (Gemini, Groq, OpenRouter, Ollama); every response is cached so experiments re-score for free.
- **Evaluation-driven prompt iteration.** Each prompt version is scored against the gold labels,
  errors are analyzed, and changes target specific error patterns. Prompt versions are never edited
  after being scored.

## Development results (dev split, 102 reviews)

| | Sentiment macro-F1 | Topic F1 |
|---|---|---|
| Star rating as a label | 0.48 | |
| Always "positive" | 0.30 | |
| LLM, prompt v1 | 0.89 [0.77, 0.97] | 0.90 [0.84, 0.94] |
| LLM, prompt v2 (run 1) | 0.87 [0.74, 0.96] | 0.92 [0.87, 0.96] |
| LLM, prompt v2 (mean of 3 runs, range) | 0.89 (0.87-0.91) | 0.93 (0.92-0.94) |
| LLM, prompt v3 few-shot (mean of 3 runs, range) | 0.88 (0.87-0.91) | 0.95 (0.95-0.96) |
| **LLM, prompt v4, final (mean of 3 runs, range)** | **0.94 (0.92-0.95)** | **0.96 (0.96-0.96)** |
| Local Qwen 2.5 7B, same prompt v4 (mean of 3 runs, range) | 0.85 (0.85-0.85) | 0.80 (0.80-0.81) |

Brackets: 95% bootstrap intervals (which reviews are sampled). The last row shows model noise: the
same prompt run 3 times varies by 0.03 in sentiment macro-F1, more than the v1 → v2 gap, so the two
prompts are indistinguishable on sentiment. v3 (8 labeled examples from other restaurants) improves
topics beyond run-to-run noise; its sentiment is unchanged overall but reads plain "جيد" (good) as
neutral too often. v4, the final frozen prompt, adds one guidelines rule ("جيد" and other approval
words are positive) and fixes that, with no review getting worse. No evidence quote was invented in any version (one quote
differed only by an Arabic spelling variant).

LLM rows use Gemini 3.5 Flash-Lite (~$0.51 per 1,000 reviews). A local open-weight model (Qwen 2.5 7B
via Ollama, on a 6 GB laptop GPU) with the same frozen prompt is free and private but clearly worse: it
ignores several labeling rules stated in the prompt, rewrites some evidence quotes instead of copying
them, and takes 5-13× longer per review. Gemini was chosen on dev.

## Test results (154 reviews, labeled blind, scored once)

| | Sentiment accuracy | Sentiment macro-F1 | Topic F1 |
|---|---|---|---|
| Star rating as a label | 0.82 | 0.56 | |
| Always "positive" | 0.84 | 0.31 | |
| **Gemini 3.5 Flash-Lite, prompt v4** | **0.96** | **0.85** [0.70, 0.95] | **0.96** [0.93, 0.98] |

Topic quality matches dev exactly, and all 181 evidence quotes are copied verbatim from the reviews.
Sentiment macro-F1 is lower than on dev because the test split has only 5 neutral reviews: all 5 are
found, but 5 other reviews (mostly mixed "good but..." reviews) are also called neutral, which halves
neutral precision. Accuracy holds at 0.96.

## Dataset

[OCLAR - Opinion Corpus for Lebanese Arabic Reviews](https://archive.ics.uci.edu/dataset/499/opinion+corpus+for+lebanese+arabic+reviews+oclar)
(UCI Machine Learning Repository). Columns: `pagename`, `review`, `rating` (1-5).

> Omari, M., Al-Hajj, M., Hammami, N., & Sabra, A. (2019). Opinion Corpus for Lebanese Arabic
> Reviews (OCLAR) [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5SP66

Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The raw data is not
modified; short review excerpts appear in prompts, docs and screenshots.

The dataset is not committed. Download it and place the CSV, unmodified, at:

```
data/raw/OCLAR - Opinion Corpus for Lebanese Arabic Reviews.csv
```

## Setup

Requires [uv](https://docs.astral.sh/uv/).

```
uv sync
cp .env.example .env    # then set LLM_API_KEY (and optionally another provider/model)
```

## Pipeline

```
uv run python -m cfi.data                              # filter the business into data/interim/
uv run python -m cfi.labeling create                   # create the labeling sheet (eval/*_labeling.xlsx)
uv run python -m cfi.labeling export                   # validate labels, write eval/*_gold.csv
uv run python -m cfi.search_labeling create|export     # search relevance sheet, write eval/*_search_gold.csv
uv run python -m cfi.search_eval --system gemini       # score search (bm25|bge-m3|gemini|hybrid) on dev queries
uv run python -m cfi.extract --prompt extract_v4       # run the LLM (final prompt) on the dev split
uv run python -m cfi.evaluate --prompt extract_v4      # score against gold, save eval/results/
```

`extract` and `evaluate` take `--split dev|test`; `extract` takes `--limit N` for a smoke test.

## Web app

```
uv run python -m cfi.predictions          # final predictions (dev + test) → data/processed/
uv run python -m cfi.search index         # embed the reviews once, for search by meaning (needs the Gemini key)
uv run uvicorn cfi.app:app --reload       # then open http://localhost:8000
uv run pytest                             # tests
```

Four pages, rendered on the server. Sentiment and topics come from the stored predictions; only the Ask page calls the LLM:

- **Overview**: sentiment split, praise and complaints per topic, top complaints quoted from reviews.
- **Reviews**: filter by sentiment, topic, and praise or complaint, and search by meaning in any language
  (the 10 best matches; only the typed query is sent to Gemini, and the box falls back to exact text when
  Gemini is unavailable). The model's evidence is highlighted in each review (green praise, red complaint).
- **Ask**: type a question in English or Arabic. The LLM requests counts and reviews through read-only tools, and
  each sentence of the answer links to its evidence. Code checks that evidence before anything is shown: a sentence
  citing a review the model never received, or a count no tool returned, is removed. Each new question costs about
  $0.002, so length and number of questions are limited (per visitor and in total), and repeated ones are free.
  Questions are sent to Gemini and are not saved to disk.
- **Model quality**: dev and test scores against the hand labels, and every review where they disagree.

The same data is available as JSON under `/api/...`; `/docs` lists the endpoints.

![Ask page: "How is the service?" answered with counts and links to the cited reviews](docs/images/ask.png)

![Search by meaning: an English query finds Arabic reviews about slow or bad service](docs/images/search.png)

| Overview | Model quality |
|---|---|
| ![Overview page: sentiment split, praise and complaints per topic, top complaints](docs/images/overview.png) | ![Model quality page: dev and test scores with bootstrap intervals, per-class scores](docs/images/quality.png) |

## Layout

```
data/raw/         original dataset, never modified (gitignored)
data/interim/     cleaned / filtered data (gitignored)
data/processed/   cached LLM responses and embeddings, extraction outputs, error lists (gitignored)
docs/             experiment log, screenshots (docs/images/)
eval/             labeling guidelines, gold labels, search queries and relevance labels, results (versioned)
prompts/          versioned prompt templates
notebooks/        exploration
src/cfi/          application code
tests/
```
