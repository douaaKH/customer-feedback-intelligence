import argparse
import json
from pathlib import Path

import pandas as pd
from openai import APIStatusError, RateLimitError

from cfi import config
from cfi.data import load_business
from cfi.labeling import SENTIMENTS, TOPICS, gold_path
from cfi.llm import LLM

ASPECT_SENTIMENTS = {"positive": "+", "negative": "-"}


def load_prompt(name: str) -> str:
    return (config.PROMPTS_DIR / f"{name}.md").read_text(encoding="utf-8")


def parse_output(output: dict, review: str) -> dict:
    """Validate the model's JSON against the schema and convert aspects to gold-label tags.

    Invalid parts are dropped and recorded in `problems` rather than raising, because
    schema violations are themselves something we measure.
    """
    problems = [] if isinstance(output, dict) else ["output is not a JSON object"]
    output = output if isinstance(output, dict) else {}
    sentiment = output.get("sentiment")
    if sentiment not in SENTIMENTS:
        problems.append(f"invalid sentiment {sentiment!r}")
        sentiment = ""

    tags, unsupported = [], 0
    for aspect in output.get("aspects") or []:
        topic, polarity = aspect.get("topic"), aspect.get("sentiment")
        if topic not in TOPICS or polarity not in ASPECT_SENTIMENTS:
            problems.append(f"invalid aspect {aspect!r}")
            continue
        tags.append(f"{topic}{ASPECT_SENTIMENTS[polarity]}")
        evidence = aspect.get("evidence") or ""
        if not evidence or evidence not in review:
            unsupported += 1

    return {
        "sentiment": sentiment,
        "topics": ";".join(tags),
        "n_aspects": len(tags),
        "n_unsupported_evidence": unsupported,
        "problems": "; ".join(problems),
    }


def extract(reviews: pd.DataFrame, prompt_name: str, llm: LLM) -> pd.DataFrame:
    system = load_prompt(prompt_name)
    rows = []
    for i, row in enumerate(reviews.itertuples(), 1):
        try:
            output = llm.complete_json(system, row.review)
            parsed = parse_output(output, row.review)
        except RateLimitError:
            raise  # quota exhausted: stop; cached reviews are skipped when re-run
        except (json.JSONDecodeError, APIStatusError) as e:
            output, parsed = None, {"sentiment": "", "topics": "", "problems": f"{type(e).__name__}: {e}"}
        rows.append({"review_id": row.review_id, **parsed, "raw": json.dumps(output, ensure_ascii=False)})
        print(f"[{i}/{len(reviews)}] {row.review_id}: {parsed['sentiment']} {parsed['topics']} {parsed['problems']}")
    return pd.DataFrame(rows)


def output_path(prompt_name: str, model: str, split: str) -> Path:
    model_slug = model.replace("/", "_").replace(":", "_")
    return config.PROCESSED_DIR / f"{config.BUSINESS.lower()}_{split}_{prompt_name}_{model_slug}.csv"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run LLM sentiment/topic extraction on a gold split")
    parser.add_argument("--prompt", default="extract_v1")
    parser.add_argument("--split", default="dev", choices=["dev", "test"])
    parser.add_argument("--limit", type=int, help="only the first N reviews (smoke test)")
    args = parser.parse_args()

    split = pd.read_csv(gold_path())[["review_id", "split"]]
    reviews = load_business().merge(split, on="review_id")
    reviews = reviews[reviews["split"] == args.split].head(args.limit)

    llm = LLM()
    results = extract(reviews, args.prompt, llm)
    path = output_path(args.prompt, llm.model, args.split)
    results.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
