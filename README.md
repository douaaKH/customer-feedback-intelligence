# Customer Feedback Intelligence

AI-powered analysis of Lebanese Arabic customer reviews: LLM-based sentiment and topic
extraction, semantic search, and question answering grounded in the original reviews.

Current scope: a single business (`Barbar`, 256 reviews), configurable via `CFI_BUSINESS`.

## Dataset

[OCLAR - Opinion Corpus for Lebanese Arabic Reviews](https://archive.ics.uci.edu/dataset/499/opinion+corpus+for+lebanese+arabic+reviews+oclar)
(UCI Machine Learning Repository). Columns: `pagename`, `review`, `rating` (1-5).

> Omari, M., Al-Hajj, M., Hammami, N., & Sabra, A. (2019). Opinion Corpus for Lebanese Arabic
> Reviews (OCLAR) [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5SP66

The dataset is not committed. Download it and place the CSV, unmodified, at:

```
data/raw/OCLAR - Opinion Corpus for Lebanese Arabic Reviews.csv
```

## Setup

Requires [uv](https://docs.astral.sh/uv/).

```
uv sync
cp .env.example .env
```

## Layout

```
data/raw/         original dataset, never modified (gitignored)
data/interim/     cleaned / filtered data (gitignored)
data/processed/   embeddings, indexes, cached LLM outputs (gitignored)
eval/             versioned evaluation sets
prompts/          versioned prompt templates
notebooks/        exploration
src/cfi/          application code
tests/
```
