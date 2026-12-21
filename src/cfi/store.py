"""Answers questions about the predictions file: filter reviews, count topics, report model quality.

Plain Python with no web code. `app.py` calls these functions to answer requests, and the tests call
them directly. Every function takes the list of reviews as an argument instead of reading a global, so a
test can pass a small hand-made list.

Gold labels stay out of everything except `quality()`: the rest is what a business user would see.
"""

import json
from pathlib import Path

from cfi import config
from cfi.extract import run_name
from cfi.labeling import SENTIMENTS, TOPICS
from cfi.predictions import output_file
from cfi.text import normalize


def load(path: Path | None = None) -> dict:
    """The whole predictions file: metadata plus `reviews`. Built by `python -m cfi.predictions`."""
    path = path or output_file()
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run `uv run python -m cfi.predictions` first")
    return json.loads(path.read_text(encoding="utf-8"))


def public(review: dict) -> dict:
    """A review as the business user sees it: the model's output, without the gold labels."""
    return {k: v for k, v in review.items() if k != "gold"}


def matches_topic(review: dict, topic: str) -> bool:
    """"price" matches praise or complaint about price; "price+" or "price-" only that one."""
    tags = review["prediction"]["topics"]
    if topic.endswith(("+", "-")):
        return topic in tags
    return any(tag[:-1] == topic for tag in tags)


def filter_reviews(
    reviews: list[dict],
    sentiment: str | None = None,
    topic: str | None = None,
    split: str | None = None,
    q: str | None = None,
) -> list[dict]:
    """Reviews matching every filter given; a filter left as None is ignored.

    The text search ignores Arabic spelling variants (ة and ه, alef forms...) so "وجبه" finds "وجبة".
    This only affects matching: the text returned is never changed.
    """
    query = normalize(q) if q else ""
    return [
        r for r in reviews
        if (sentiment is None or r["prediction"]["sentiment"] == sentiment)
        and (topic is None or matches_topic(r, topic))
        and (split is None or r["split"] == split)
        and (not query or query in normalize(r["text"]))
    ]


SEARCH_RESULTS = 10


def search(reviews: list[dict], query: str, rank, limit: int = SEARCH_RESULTS, **filters) -> list[dict]:
    """The best matches for `query` by meaning, best first: `rank(query)` orders the review ids, then the
    other filters (sentiment, topic, split) remove reviews, then the first `limit` are kept.

    `rank` comes from cfi.search (the embedding model), or a fake one in tests. There is no "nothing
    found" cut-off: the closest reviews are always returned (docs/experiments.md §12).
    """
    by_id = {r["review_id"]: r for r in reviews}
    ranked = [by_id[i] for i in rank(query) if i in by_id]
    return filter_reviews(ranked, **filters)[:limit]


def get_review(reviews: list[dict], review_id: int) -> dict | None:
    return next((r for r in reviews if r["review_id"] == review_id), None)


def summary(reviews: list[dict]) -> dict:
    """The overview: sentiment split, and for each topic how many reviews praise it or complain about it.

    A review counts once per tag, even when it has two quotes for the same tag.
    """
    sentiment = {s: 0 for s in SENTIMENTS}
    topics = {t: {"positive": 0, "negative": 0} for t in TOPICS}
    for r in reviews:
        if r["prediction"]["sentiment"] in sentiment:
            sentiment[r["prediction"]["sentiment"]] += 1
        for tag in r["prediction"]["topics"]:
            topics[tag[:-1]]["positive" if tag.endswith("+") else "negative"] += 1
    return {
        "total": len(reviews),
        "sentiment": sentiment,
        "topics": topics,
        "reviews_with_topics": sum(bool(r["prediction"]["topics"]) for r in reviews),
    }


MIN_QUOTE = 8  # characters; shorter quotes are shown only when there is nothing longer


def top_quotes(reviews: list[dict], sentiment: str = "negative", per_topic: int = 3) -> list[dict]:
    """For each topic, how many reviews praise (or criticize) it and a few short evidence quotes.

    Topics are ordered by number of reviews, most first; topics with none are left out. Short quotes
    read best in a summary, but one or two words ("الخدمة") say nothing on their own: the shortest quotes
    of at least MIN_QUOTE characters come first, then the very short ones if needed.
    """
    topics: dict[str, dict] = {}
    for r in reviews:
        for a in r["prediction"]["aspects"]:
            if a["sentiment"] != sentiment:
                continue
            entry = topics.setdefault(a["topic"], {"review_ids": set(), "quotes": set()})
            entry["review_ids"].add(r["review_id"])
            if a["evidence"]:
                entry["quotes"].add(a["evidence"])
    rows = [
        {"topic": topic, "count": len(e["review_ids"]),
         "quotes": sorted(e["quotes"], key=lambda q: (len(q) < MIN_QUOTE, len(q), q))[:per_topic]}
        for topic, e in topics.items()
    ]
    return sorted(rows, key=lambda row: (-row["count"], TOPICS.index(row["topic"])))


def disagreements(reviews: list[dict]) -> list[dict]:
    """Reviews where the model and the gold labels differ, with both side by side."""
    rows = []
    for r in reviews:
        pred, gold = r["prediction"], r["gold"]
        differs = [part for part, same in (("sentiment", pred["sentiment"] == gold["sentiment"]),
                                           ("topics", pred["topics"] == gold["topics"])) if not same]
        if differs:
            rows.append({
                "review_id": r["review_id"], "split": r["split"], "text": r["text"], "differs": differs,
                "prediction": {"sentiment": pred["sentiment"], "topics": pred["topics"]},
                "gold": gold,
            })
    return rows


def split_metrics(prompt: str, model: str, split: str) -> dict | None:
    """Headline scores saved by `cfi.evaluate` for run 1 of a split (the run the UI shows)."""
    path = config.EVAL_DIR / "results" / f"{run_name(prompt, model, split)}.json"
    if not path.exists():
        return None
    result = json.loads(path.read_text(encoding="utf-8"))
    sentiment, topics = result["sentiment"], result["topics"]
    return {
        "n": result["n"],
        "sentiment_accuracy": sentiment["llm"]["accuracy"],
        "sentiment_macro_f1": sentiment["llm"]["macro_f1"],
        "sentiment_macro_f1_ci": sentiment["llm"]["macro_f1_ci"],
        "sentiment_per_class": {s: sentiment["per_class"][s] for s in SENTIMENTS},
        "topic_f1": topics["with_polarity"]["f1"],
        "topic_f1_ci": topics["with_polarity"]["f1_ci"],
        "topic_macro_f1": topics["macro_f1"],
        "topic_exact_match": topics["exact_match"],
        "baseline_rating_macro_f1": sentiment["baseline_rating"]["macro_f1"],
        "baseline_majority_macro_f1": sentiment["baseline_majority"]["macro_f1"],
    }


def quality(data: dict) -> dict:
    """Model-quality page: scores per split and every disagreement with the gold labels."""
    return {
        "prompt": data["prompt"],
        "model": data["model"],
        "metrics": {split: split_metrics(data["prompt"], data["model"], split) for split in ("dev", "test")},
        "disagreements": disagreements(data["reviews"]),
    }
