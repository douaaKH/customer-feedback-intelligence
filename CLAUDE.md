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
- Dev gold labels: done (102). Test labels: **not labeled yet** (154).
- Extraction prompts: `extract_v1` (baseline), `extract_v2` (current).
- Model: `gemini-3.5-flash-lite` via OpenAI-compatible client (`src/cfi/llm.py`).
- Run-to-run variation measured for v2 (3 runs): sentiment macro-F1 0.87-0.91, topic F1 0.92-0.94.
  v1 vs v2 sentiment is within noise. Every prompt is now scored from 3 runs. See `docs/experiments.md` §4.
- Guidelines: bare "طيب" = `food+` (added after v2; v3 must include it).
- Not started: embeddings, RAG / QA, UI, other models, few-shot prompting.

## Next steps (agreed order)

1. ~~Run-to-run variation~~ done (v2, `--run N`, `cfi.variation`).
2. **Few-shot v3**: examples from **other OCLAR businesses** (not Barbar), labeled under the same
   guidelines. Target mixed-review verdicts and mild one-word praise.
3. Optionally compare **one other model** on the same prompt / gold set.
4. Freeze prompt + model; user labels the **test** split blind; one final test run; then move on
   to question answering (full-context baseline first; RAG as a comparison later).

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
- Prefer error-pattern analysis over chasing small score deltas on n=102 (sentiment intervals are
  ~±0.10). Topic per-topic and macro-F1 (topics with ≥5 gold tags) matter more than accuracy alone.

## Key commands

```
uv sync
uv run python -m cfi.data
uv run python -m cfi.labeling create|export
uv run python -m cfi.extract --prompt extract_v2 [--limit N] [--split dev|test] [--run N]
uv run python -m cfi.evaluate --prompt extract_v2 [--split dev|test] [--run N]
uv run python -m cfi.variation --prompt extract_v2 --runs 3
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
| `src/cfi/variation.py` | Run-to-run spread, flipping and always-wrong reviews |
| `src/cfi/text.py` | Arabic normalize for evidence comparison only |
| `src/cfi/config.py` | Paths and env settings |
