import argparse
import json

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score

from cfi import config
from cfi.data import load_business
from cfi.extract import output_path, run_name, unwrap
from cfi.labeling import SENTIMENTS, TOPICS, gold_path
from cfi.text import normalize

RESULTS_DIR = config.EVAL_DIR / "results"
MIN_TOPIC_SUPPORT = 5  # topics with fewer gold tags are too noisy to include in macro-F1
N_BOOTSTRAP = 1000


def rating_to_sentiment(rating: int) -> str:
    return "negative" if rating <= 2 else "neutral" if rating == 3 else "positive"


def tag_set(tags: str) -> set[str]:
    return set(filter(None, tags.split(";")))


def set_prf(gold: list[set], pred: list[set]) -> dict:
    """Micro precision/recall/F1 over (review, tag) pairs."""
    tp = sum(len(g & p) for g, p in zip(gold, pred))
    fp = sum(len(p - g) for g, p in zip(gold, pred))
    fn = sum(len(g - p) for g, p in zip(gold, pred))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "support": tp + fn, "predicted": tp + fp}


def sentiment_scores(y_true: pd.Series, y_pred: pd.Series) -> dict:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, labels=SENTIMENTS, average="macro", zero_division=0),
    }


def sentiment_macro_f1(df: pd.DataFrame) -> float:
    return f1_score(df["sentiment_gold"], df["sentiment_pred"], labels=SENTIMENTS, average="macro", zero_division=0)


def topic_f1(df: pd.DataFrame) -> float:
    return set_prf(df["topics_gold"].map(tag_set).tolist(), df["topics_pred"].map(tag_set).tolist())["f1"]


def bootstrap_ci(df: pd.DataFrame, metric, seed: int = 0) -> list[float]:
    """95% interval of `metric` over the reviews resampled with replacement (no new predictions)."""
    rng = np.random.default_rng(seed)
    scores = [metric(df.iloc[rng.integers(0, len(df), len(df))]) for _ in range(N_BOOTSTRAP)]
    return [float(np.percentile(scores, 2.5)), float(np.percentile(scores, 97.5))]


def check_evidence(df: pd.DataFrame) -> list[dict]:
    """Classify each evidence quote as `exact`, `normalized` (spelling variant only) or `not_found`."""
    checks = []
    for row in df.itertuples():
        output = unwrap(json.loads(row.raw))[0] if row.raw else None
        aspects = output.get("aspects") if isinstance(output, dict) else None
        for aspect in aspects or []:
            evidence = (aspect.get("evidence") or "") if isinstance(aspect, dict) else ""
            if evidence and evidence in row.review:
                level = "exact"
            elif evidence and normalize(evidence) in normalize(row.review):
                level = "normalized"
            else:
                level = "not_found"
            checks.append({"review_id": row.review_id, "evidence": evidence, "level": level})
    return checks


def evaluate(df: pd.DataFrame) -> dict:
    """`df` has one row per labeled review with gold (`*_gold`) and predicted (`*_pred`) columns."""
    y_true = df["sentiment_gold"]
    sentiment = {
        "llm": {**sentiment_scores(y_true, df["sentiment_pred"]), "macro_f1_ci": bootstrap_ci(df, sentiment_macro_f1)},
        "baseline_rating": sentiment_scores(y_true, df["rating"].map(rating_to_sentiment)),
        "baseline_majority": sentiment_scores(y_true, pd.Series("positive", index=df.index)),
        "per_class": classification_report(
            y_true, df["sentiment_pred"], labels=SENTIMENTS, output_dict=True, zero_division=0
        ),
    }

    gold = df["topics_gold"].map(tag_set).tolist()
    pred = df["topics_pred"].map(tag_set).tolist()

    def topics_only(sets: list[set]) -> list[set]:
        return [{tag[:-1] for tag in s} for s in sets]

    def only(topic: str, sets: list[set]) -> list[set]:
        return [{t for t in s if t == topic} for s in sets]

    no_topic = [p for g, p in zip(gold, pred) if not g]
    per_topic = {t: set_prf(only(t, topics_only(gold)), only(t, topics_only(pred))) for t in TOPICS}
    macro_topics = [t for t, m in per_topic.items() if m["support"] >= MIN_TOPIC_SUPPORT]
    topics = {
        "with_polarity": {**set_prf(gold, pred), "f1_ci": bootstrap_ci(df, topic_f1)},
        "topic_only": set_prf(topics_only(gold), topics_only(pred)),
        "macro_f1": sum(per_topic[t]["f1"] for t in macro_topics) / len(macro_topics) if macro_topics else None,
        "macro_f1_topics": macro_topics,
        "per_topic": per_topic,
        "exact_match": sum(g == p for g, p in zip(gold, pred)) / len(gold),
        "no_topic_reviews": len(no_topic),
        "no_topic_correctly_empty": sum(not p for p in no_topic) / len(no_topic) if no_topic else None,
    }

    evidence = check_evidence(df)
    output_format = {
        "reviews_with_problems": int((df["problems"] != "").sum()),
        "evidence": {level: sum(c["level"] == level for c in evidence) for level in ["exact", "normalized", "not_found"]},
        "evidence_failures": [c for c in evidence if c["level"] != "exact"],
    }
    return {"n": len(df), "sentiment": sentiment, "topics": topics, "format": output_format}


def load_comparison(prompt: str, model: str, split: str, run: int = 1) -> pd.DataFrame:
    gold = pd.read_csv(gold_path(), dtype=str, keep_default_na=False)
    gold = gold[(gold["split"] == split) & (gold["sentiment"] != "")].astype({"review_id": int})
    pred = pd.read_csv(output_path(prompt, model, split, run), keep_default_na=False)
    reviews = load_business()[["review_id", "review", "rating"]]
    return (
        gold.merge(pred, on="review_id", suffixes=("_gold", "_pred"))
        .merge(reviews, on="review_id")
    )


def print_report(results: dict, df: pd.DataFrame) -> None:
    s, t, f = results["sentiment"], results["topics"], results["format"]
    print(f"\n=== Overall sentiment (n={results['n']}) ===")
    for name in ["llm", "baseline_rating", "baseline_majority"]:
        print(f"{name:<18} accuracy {s[name]['accuracy']:.2f}   macro-F1 {s[name]['macro_f1']:.2f}")
    low, high = s["llm"]["macro_f1_ci"]
    print(f"LLM macro-F1 95% interval (bootstrap): [{low:.2f}, {high:.2f}]")
    print("\nPer class (LLM):")
    for label in SENTIMENTS:
        c = s["per_class"][label]
        print(f"  {label:<9} precision {c['precision']:.2f}  recall {c['recall']:.2f}  "
              f"F1 {c['f1-score']:.2f}  support {int(c['support'])}")
    print("\nConfusion matrix (rows = gold, columns = LLM):")
    print(pd.crosstab(df["sentiment_gold"], df["sentiment_pred"]).to_string())

    print("\n=== Topics ===")
    for name in ["with_polarity", "topic_only"]:
        m = t[name]
        print(f"{name:<14} precision {m['precision']:.2f}  recall {m['recall']:.2f}  F1 {m['f1']:.2f}  "
              f"(gold {m['support']}, predicted {m['predicted']})")
    low, high = t["with_polarity"]["f1_ci"]
    print(f"with_polarity F1 95% interval (bootstrap): [{low:.2f}, {high:.2f}]")
    if t["macro_f1"] is not None:
        print(f"macro-F1 (topic only) {t['macro_f1']:.2f} over {len(t['macro_f1_topics'])} topics "
              f"with >= {MIN_TOPIC_SUPPORT} gold tags: {', '.join(t['macro_f1_topics'])}")
    print(f"exact match per review: {t['exact_match']:.2f}")
    print(f"reviews with no gold topic: {t['no_topic_reviews']}, model also predicted none: "
          f"{t['no_topic_correctly_empty']:.2f}")
    print("\nPer topic (ignoring polarity):")
    for topic, m in t["per_topic"].items():
        if m["support"] or m["predicted"]:
            print(f"  {topic:<12} precision {m['precision']:.2f}  recall {m['recall']:.2f}  "
                  f"F1 {m['f1']:.2f}  gold {m['support']}  predicted {m['predicted']}")

    print("\n=== Output format ===")
    print(f"reviews with schema problems: {f['reviews_with_problems']}")
    e = f["evidence"]
    print(f"evidence quotes: {e['exact']} exact, {e['normalized']} spelling variant only, "
          f"{e['not_found']} not found in review")
    for c in f["evidence_failures"]:
        print(f"  {c['review_id']} [{c['level']}] {c['evidence']!r}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Score an extraction run against the gold labels")
    parser.add_argument("--prompt", default="extract_v1")
    parser.add_argument("--model", default=config.LLM_MODEL)
    parser.add_argument("--split", default="dev", choices=["dev", "test"])
    parser.add_argument("--run", type=int, default=1)
    args = parser.parse_args()

    df = load_comparison(args.prompt, args.model, args.split, args.run)
    results = evaluate(df)
    print_report(results, df)

    run = run_name(args.prompt, args.model, args.split, args.run)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / f"{run}.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    errors = df[(df["sentiment_gold"] != df["sentiment_pred"]) | (df["topics_gold"].map(tag_set) != df["topics_pred"].map(tag_set))]
    errors_path = config.PROCESSED_DIR / f"{run}_errors.csv"
    errors[["review_id", "review", "rating", "sentiment_gold", "sentiment_pred", "topics_gold", "topics_pred",
            "unsure", "notes", "problems"]].to_csv(errors_path, index=False, encoding="utf-8-sig")
    print(f"\nSaved metrics to {RESULTS_DIR / (run + '.json')}")
    print(f"Saved {len(errors)} disagreements to {errors_path}")


if __name__ == "__main__":
    main()
