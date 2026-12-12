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


def unwrap(output):
    """Accept a JSON object wrapped in a one-element list (seen with few-shot prompts) and report it.

    The content is usable, so it is scored, but the wrapping is still recorded as a format problem.
    """
    if isinstance(output, list) and len(output) == 1 and isinstance(output[0], dict):
        return output[0], ["output wrapped in a list"]
    return output, []


def parse_output(output: dict) -> dict:
    """Validate the model's JSON against the schema and convert aspects to gold-label tags.

    Invalid parts are dropped and recorded in `problems` rather than raising, because
    schema violations are themselves something we measure. Evidence is checked at evaluation.
    """
    output, problems = unwrap(output)
    if not isinstance(output, dict):
        problems.append("output is not a JSON object")
    output = output if isinstance(output, dict) else {}
    sentiment = output.get("sentiment")
    if sentiment not in SENTIMENTS:
        problems.append(f"invalid sentiment {sentiment!r}")
        sentiment = ""

    tags = []
    for aspect in output.get("aspects") or []:
        topic, polarity = (aspect.get("topic"), aspect.get("sentiment")) if isinstance(aspect, dict) else (None, None)
        if topic not in TOPICS or polarity not in ASPECT_SENTIMENTS:
            problems.append(f"invalid aspect {aspect!r}")
            continue
        tags.append(f"{topic}{ASPECT_SENTIMENTS[polarity]}")

    return {"sentiment": sentiment, "topics": ";".join(tags), "problems": "; ".join(problems)}


def extract(reviews: pd.DataFrame, prompt_name: str, llm: LLM, run: int = 1) -> pd.DataFrame:
    system = load_prompt(prompt_name)
    rows = []
    for i, row in enumerate(reviews.itertuples(), 1):
        llm.last_meta = {}
        try:
            output = llm.complete_json(system, row.review, run=run)
            parsed = parse_output(output)
        except RateLimitError:
            raise  # quota exhausted: stop; cached reviews are skipped when re-run
        except (json.JSONDecodeError, APIStatusError) as e:
            output, parsed = None, {"sentiment": "", "topics": "", "problems": f"{type(e).__name__}: {e}"}
        meta = {k: v for k, v in llm.last_meta.items() if k != "cached"}
        rows.append({"review_id": row.review_id, **parsed, "raw": json.dumps(output, ensure_ascii=False), **meta})
        print(f"[{i}/{len(reviews)}] {row.review_id}: {parsed['sentiment']} {parsed['topics']} {parsed['problems']}")
    return pd.DataFrame(rows)


def run_name(prompt_name: str, model: str, split: str, run: int = 1) -> str:
    """Identifies one extraction run; run 1 has no suffix so pre-existing outputs keep their names."""
    model_slug = model.replace("/", "_").replace(":", "_")
    suffix = "" if run == 1 else f"_run{run}"
    return f"{config.BUSINESS.lower()}_{split}_{prompt_name}_{model_slug}{suffix}"


def output_path(prompt_name: str, model: str, split: str, run: int = 1) -> Path:
    return config.PROCESSED_DIR / f"{run_name(prompt_name, model, split, run)}.csv"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run LLM sentiment/topic extraction on a gold split")
    parser.add_argument("--prompt", default="extract_v1")
    parser.add_argument("--split", default="dev", choices=["dev", "test"])
    parser.add_argument("--limit", type=int, help="only the first N reviews (smoke test)")
    parser.add_argument("--run", type=int, default=1, help="repeat number: N > 1 re-samples instead of reading run 1's cache")
    args = parser.parse_args()

    split = pd.read_csv(gold_path())[["review_id", "split"]]
    reviews = load_business().merge(split, on="review_id")
    reviews = reviews[reviews["split"] == args.split].head(args.limit)

    llm = LLM()
    results = extract(reviews, args.prompt, llm, run=args.run)
    path = output_path(args.prompt, llm.model, args.split, args.run)
    results.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
