import argparse
import json

import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score

from cfi import config
from cfi.data import load_business
from cfi.extract import output_path
from cfi.labeling import SENTIMENTS, TOPICS, gold_path

RESULTS_DIR = config.EVAL_DIR / "results"
MIN_TOPIC_SUPPORT = 5  # topics with fewer gold tags are too noisy to include in macro-F1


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


def evaluate(df: pd.DataFrame) -> dict:
    """`df` has one row per labeled review with gold (`*_gold`) and predicted (`*_pred`) columns."""
    y_true = df["sentiment_gold"]
    sentiment = {
        "llm": sentiment_scores(y_true, df["sentiment_pred"]),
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
        "with_polarity": set_prf(gold, pred),
        "topic_only": set_prf(topics_only(gold), topics_only(pred)),
        "macro_f1": sum(per_topic[t]["f1"] for t in macro_topics) / len(macro_topics) if macro_topics else None,
        "macro_f1_topics": macro_topics,
        "per_topic": per_topic,
        "exact_match": sum(g == p for g, p in zip(gold, pred)) / len(gold),
        "no_topic_reviews": len(no_topic),
        "no_topic_correctly_empty": sum(not p for p in no_topic) / len(no_topic) if no_topic else None,
    }

    n_aspects = df["n_aspects"].sum()
    output_format = {
        "reviews_with_problems": int((df["problems"] != "").sum()),
        "unsupported_evidence": int(df["n_unsupported_evidence"].sum()),
        "aspects": int(n_aspects),
    }
    return {"n": len(df), "sentiment": sentiment, "topics": topics, "format": output_format}


def load_comparison(prompt: str, model: str, split: str) -> pd.DataFrame:
    gold = pd.read_csv(gold_path(), dtype=str, keep_default_na=False)
    gold = gold[(gold["split"] == split) & (gold["sentiment"] != "")].astype({"review_id": int})
    pred = pd.read_csv(output_path(prompt, model, split), keep_default_na=False)
    pred[["n_aspects", "n_unsupported_evidence"]] = (
        pred[["n_aspects", "n_unsupported_evidence"]].replace("", 0).astype(int)
    )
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
    print(f"aspects with evidence not found in review: {f['unsupported_evidence']} / {f['aspects']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Score an extraction run against the gold labels")
    parser.add_argument("--prompt", default="extract_v1")
    parser.add_argument("--model", default=config.LLM_MODEL)
    parser.add_argument("--split", default="dev", choices=["dev", "test"])
    args = parser.parse_args()

    df = load_comparison(args.prompt, args.model, args.split)
    results = evaluate(df)
    print_report(results, df)

    run = f"{config.BUSINESS.lower()}_{args.split}_{args.prompt}_{args.model.replace('/', '_').replace(':', '_')}"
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
