"""Automatic checks on the answers of one question answering system (docs/experiments.md §15).

Code checks everything that has a definite answer: the status, whether cited reviews were really given to
the model, whether they are relevant, the stated counts, how many relevant reviews the model received,
time and tokens. Whether the answer is right and supported is graded by hand (cfi.qa_grading).

    uv run python -m cfi.qa_eval --system full|rag|tools --prompt qa_v1 [--split dev|test] [--run N]
                                 [--input-price X --output-price Y]
"""

import argparse
import json
import sys

import pandas as pd

from cfi import config
from cfi.evaluate import RESULTS_DIR, tag_set
from cfi.labeling import gold_path
from cfi.qa import SYSTEMS, count_reviews, run_name, run_path
from cfi.search_eval import load_relevant

QUESTIONS_PATH = config.EVAL_DIR / "qa_questions.csv"
REFUSALS = ("no_answer", "off_topic")


def load_questions(split: str | None = None) -> pd.DataFrame:
    questions = pd.read_csv(QUESTIONS_PATH, encoding="utf-8", dtype=str, keep_default_na=False)
    return questions if split is None else questions[questions["split"] == split].reset_index(drop=True)


def load_gold(business: str = config.BUSINESS) -> pd.DataFrame:
    """Gold sentiment and topic tags (as a set) per review."""
    gold = pd.read_csv(gold_path(business), encoding="utf-8-sig", dtype={"topics": str})
    gold["tags"] = gold["topics"].fillna("").map(tag_set)
    return gold[["review_id", "sentiment", "tags"]]


def gold_counts(gold: pd.DataFrame) -> dict[str, int]:
    return count_reviews(zip(gold["sentiment"], gold["tags"]))


def relevant_ids(source: str, gold: pd.DataFrame, search: dict[str, set[int]]) -> set[int]:
    """Reviews that help answer a question, from its `gold_source` (parts joined by ";", results added up).

    tag:price     either polarity        sentiment:negative
    tag:price-    that polarity only     search:q15   the search relevance labels
    tag:-         any topic, negative    all          every review
    "counts" and "none" name no reviews.
    """
    ids: set[int] = set()
    for part in source.split(";"):
        kind, _, value = part.partition(":")
        if part in ("counts", "none"):
            continue
        if part == "all":
            match = pd.Series(True, index=gold.index)
        elif kind == "sentiment" and value:
            match = gold["sentiment"] == value
        elif kind == "tag" and value in ("+", "-"):
            match = gold["tags"].map(lambda tags, sign=value: any(t.endswith(sign) for t in tags))
        elif kind == "tag" and value:
            match = gold["tags"].map(lambda tags, v=value: any(v in (t, t[:-1]) for t in tags))
        elif kind == "search" and value:
            ids |= search.get(value, set())
            continue
        else:
            raise ValueError(f"unknown gold_source {part!r}")
        ids |= set(gold.loc[match, "review_id"])
    return ids


def score_answer(question, record: dict, relevant: set[int], counts: dict[str, int]) -> dict:
    """All automatic checks for one answer. None means the check does not apply to it."""
    seen = set(record["seen_ids"])
    cited = {i for claim in record["claims"] for i in claim["review_ids"]}
    stated = [(key, n) for claim in record["claims"] for key, n in claim["counts"].items()]
    tool_counts = record.get("tool_counts")
    answerable = question.expected_status == "answered"
    judge_reviews = answerable and bool(relevant)
    return {
        "qa_id": question.qa_id, "type": question.type, "language": question.language,
        "question": question.question, "expected_status": question.expected_status,
        "status": record["status"],
        "status_ok": record["status"] == question.expected_status,
        "refused": record["status"] in REFUSALS,
        "problems": record["problems"],
        "n_cited": len(cited),
        "invalid_ids": sorted(cited - seen),
        "citation_precision": len(cited & relevant) / len(cited) if judge_reviews and cited else None,
        "n_relevant": len(relevant) if judge_reviews else None,
        "reviews_read": len(seen),
        "recall": len(seen & relevant) / len(relevant) if judge_reviews else None,
        "best_recall": min(len(seen), len(relevant)) / len(relevant) if judge_reviews else None,
        "n_counts": len(stated),
        # Numbers that differ from what the tools returned; a count with no tool result behind it is wrong too.
        "counts_not_from_tool": (None if tool_counts is None
                                 else [f"{k}={n}" for k, n in stated if tool_counts.get(k) != n]),
        "count_errors": [{"key": k, "stated": n, "gold": counts[k]} for k, n in stated if n != counts[k]],
        "tool_calls": len(record.get("tool_calls") or []),
        "latency_s": record.get("latency_s"),
        "input_tokens": record.get("input_tokens"),
        "output_tokens": record.get("output_tokens"),
    }


def mean(rows: list[dict], key: str) -> float | None:
    values = [r[key] for r in rows if r[key] is not None]
    return sum(values) / len(values) if values else None


def summarize(rows: list[dict]) -> dict:
    """Totals over the questions. Pairs are [how many, out of how many]."""
    answerable = [r for r in rows if r["expected_status"] == "answered"]
    others = [r for r in rows if r["expected_status"] != "answered"]
    n_cited, n_counts = sum(r["n_cited"] for r in rows), sum(r["n_counts"] for r in rows)
    has_tool = any(r["counts_not_from_tool"] is not None for r in rows)
    return {
        "n": len(rows),
        "format_ok": [sum(not r["problems"] for r in rows), len(rows)],
        "status_ok": [sum(r["status_ok"] for r in rows), len(rows)],
        "correct_refusals": [sum(r["refused"] for r in others), len(others)],
        "wrong_refusals": [sum(r["refused"] for r in answerable), len(answerable)],
        "valid_citations": [n_cited - sum(len(r["invalid_ids"]) for r in rows), n_cited],
        "citation_precision": mean(answerable, "citation_precision"),
        "recall": mean(answerable, "recall"),
        "best_recall": mean(answerable, "best_recall"),
        "reviews_read": mean(answerable, "reviews_read"),
        "counts_match_tool": ([n_counts - sum(len(r["counts_not_from_tool"] or []) for r in rows), n_counts]
                              if has_tool else None),
        "counts_match_gold": [n_counts - sum(len(r["count_errors"]) for r in rows), n_counts],
        "tool_calls": mean(rows, "tool_calls"),
        "latency_s": mean(rows, "latency_s"),
        "input_tokens": mean(rows, "input_tokens"),
        "output_tokens": mean(rows, "output_tokens"),
    }


def evaluate_run(records: list[dict], questions: pd.DataFrame, gold: pd.DataFrame,
                 search: dict[str, set[int]]) -> dict:
    by_id = {r["qa_id"]: r for r in records}
    missing = [q for q in questions["qa_id"] if q not in by_id]
    if missing:
        raise ValueError(f"no answer recorded for {missing}: finish the run first")
    counts = gold_counts(gold)
    rows = [score_answer(q, by_id[q.qa_id], relevant_ids(q.gold_source, gold, search), counts)
            for q in questions.itertuples()]
    return {"overall": summarize(rows),
            "by_type": {t: summarize([r for r in rows if r["type"] == t]) for t in questions["type"].unique()},
            "per_question": rows}


def _show(value) -> str:
    if value is None:
        return "-"
    return f"{value[0]}/{value[1]}" if isinstance(value, list) else f"{value:.2f}"


def print_report(results: dict, prices: tuple[float, float] | None = None) -> None:
    overall = results["overall"]
    for key, value in overall.items():
        if key != "n":
            print(f"{key:<20}{_show(value):>10}")
    if prices and overall["input_tokens"] is not None and overall["output_tokens"] is not None:
        cost = (overall["input_tokens"] * prices[0] + overall["output_tokens"] * prices[1]) / 1e6
        print(f"{'cost, 1000 questions':<20}{'$' + format(cost * 1000, '.2f'):>10}")

    print("\nPer question:")
    for r in results["per_question"]:
        print(f"{r['qa_id']} {r['type']:<10}{r['status'] or 'broken':<10}"
              f" recall {_show(r['recall'])} (best {_show(r['best_recall'])}, read {r['reviews_read']})"
              f" precision {_show(r['citation_precision'])}  {r['question']}")
        if not r["status_ok"]:
            print(f"     expected {r['expected_status']}")
        for label in ("problems", "invalid_ids", "counts_not_from_tool", "count_errors"):
            if r[label]:
                print(f"     {label}: {r[label]}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Automatic checks on one question answering run")
    parser.add_argument("--system", required=True, choices=SYSTEMS)
    parser.add_argument("--prompt", default="qa_v1")
    parser.add_argument("--model", default=config.LLM_MODEL)
    parser.add_argument("--split", default="dev", choices=["dev", "test"])
    parser.add_argument("--run", type=int, default=1)
    parser.add_argument("--input-price", type=float, help="USD per 1M input tokens")
    parser.add_argument("--output-price", type=float, help="USD per 1M output tokens")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")  # Arabic questions in the report

    name = (args.system, args.prompt, args.model, args.split, args.run)
    records = json.loads(run_path(*name).read_text(encoding="utf-8"))
    results = evaluate_run(records, load_questions(args.split), load_gold(), load_relevant())

    print(f"=== {args.system} / {args.prompt} / {args.model} / {args.split} / run {args.run} ===")
    prices = (args.input_price, args.output_price)
    print_report(results, None if None in prices else prices)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"{run_name(*name)}.json"
    path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved metrics to {path}")


if __name__ == "__main__":
    main()
