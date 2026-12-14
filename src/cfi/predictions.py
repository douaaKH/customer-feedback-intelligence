"""Build the final predictions file that the UI reads: one record per review, dev and test together.

The UI never calls the LLM. Extraction ran offline; this module turns the scored runs (run 1 of the
frozen system on each split) into one self-contained JSON file with the review text, the model's output,
evidence positions for highlighting, and the gold labels for the model-quality page.
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from cfi import config
from cfi.data import load_business
from cfi.extract import ASPECT_SENTIMENTS, output_path, unwrap
from cfi.labeling import TOPICS, gold_path

# The system chosen on dev and scored once on test (docs/experiments.md §8-9).
FINAL_PROMPT = "extract_v4"
FINAL_MODEL = "gemini-3.5-flash-lite"


def find_span(text: str, evidence: str) -> list[int] | None:
    """Character offsets [start, end) of the evidence in the review, or None if it is not verbatim.

    Offsets are computed once here so the frontend only has to cut the string, not search Arabic text.
    """
    if not evidence:
        return None
    start = text.find(evidence)
    return None if start < 0 else [start, start + len(evidence)]


def aspects_from_raw(raw: str, text: str) -> list[dict]:
    """Valid aspects from the model's raw JSON, each with its evidence span.

    Invalid aspects are dropped (they were already counted as format problems at evaluation), and exact
    repeats (same topic, sentiment and evidence) are removed. The same tag with different evidence is
    kept: both quotes are useful to show.
    """
    try:
        output, _ = unwrap(json.loads(raw))
    except (TypeError, json.JSONDecodeError):
        return []
    if not isinstance(output, dict):
        return []

    aspects, seen = [], set()
    for aspect in output.get("aspects") or []:
        if not isinstance(aspect, dict):
            continue
        topic, sentiment = aspect.get("topic"), aspect.get("sentiment")
        if topic not in TOPICS or sentiment not in ASPECT_SENTIMENTS:
            continue
        evidence = str(aspect.get("evidence") or "")
        if (topic, sentiment, evidence) in seen:
            continue
        seen.add((topic, sentiment, evidence))
        aspects.append({"topic": topic, "sentiment": sentiment, "evidence": evidence,
                        "span": find_span(text, evidence)})
    return aspects


def tags(aspects: list[dict]) -> list[str]:
    """Unique topic tags ("food+") in a stable order: a review counts once per tag in summaries."""
    return sorted({f"{a['topic']}{ASPECT_SENTIMENTS[a['sentiment']]}" for a in aspects})


def split_tags(value) -> list[str]:
    return sorted(t for t in str(value).split(";") if t) if isinstance(value, str) else []


def build(prompt: str = FINAL_PROMPT, model: str = FINAL_MODEL) -> dict:
    reviews = load_business()
    gold = pd.read_csv(gold_path())
    runs = pd.concat(
        [pd.read_csv(output_path(prompt, model, split), encoding="utf-8-sig") for split in ("dev", "test")]
    )
    table = reviews.merge(gold, on="review_id", how="inner").merge(
        runs[["review_id", "sentiment", "problems", "raw"]],
        on="review_id", how="left", suffixes=("_gold", "_pred"),
    )

    records = []
    for row in table.itertuples():
        aspects = aspects_from_raw(row.raw, row.review)
        records.append({
            "review_id": int(row.review_id),
            "split": row.split,
            "text": row.review,
            "rating": int(row.rating),
            "prediction": {
                "sentiment": row.sentiment_pred if isinstance(row.sentiment_pred, str) else None,
                "topics": tags(aspects),
                "aspects": aspects,
                "problems": row.problems if isinstance(row.problems, str) else None,
            },
            "gold": {
                "sentiment": row.sentiment_gold,
                "topics": split_tags(row.topics),
                "unsure": row.unsure == 1,
            },
        })

    return {
        "business": config.BUSINESS,
        "prompt": prompt,
        "model": model,
        "sources": [output_path(prompt, model, s).name for s in ("dev", "test")],
        "reviews": records,
    }


def output_file() -> Path:
    return config.PROCESSED_DIR / f"{config.BUSINESS.lower()}_predictions.json"


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the predictions file the UI reads")
    parser.add_argument("--prompt", default=FINAL_PROMPT)
    parser.add_argument("--model", default=FINAL_MODEL)
    args = parser.parse_args()

    result = build(args.prompt, args.model)
    records = result["reviews"]
    aspects = [a for r in records for a in r["prediction"]["aspects"]]
    missing = [r["review_id"] for r in records if r["prediction"]["sentiment"] is None]
    print(f"{len(records)} reviews ({sum(r['split'] == 'dev' for r in records)} dev, "
          f"{sum(r['split'] == 'test' for r in records)} test), {len(aspects)} aspects")
    print("sentiment:", pd.Series([r["prediction"]["sentiment"] for r in records]).value_counts().to_dict())
    print(f"evidence without a span (not verbatim): {sum(a['span'] is None for a in aspects)}")
    print(f"reviews without a prediction: {missing or 'none'}")

    path = output_file()
    path.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
