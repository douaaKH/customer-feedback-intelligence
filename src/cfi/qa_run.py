"""Run a question answering system on the question set and save its answers (docs/experiments.md §15).

Both systems so far make one LLM call per question; they differ in the reviews they put in the prompt:

    full (A)   every review
    rag  (B)   the 10 reviews that search by meaning ranks first for the question as typed

    uv run python -m cfi.qa_run --system full|rag --prompt qa_v1 [--split dev|test] [--limit N] [--run N]
"""

import argparse
import json
import sys
import time
from collections.abc import Callable

import pandas as pd

from cfi import config
from cfi.data import load_business
from cfi.extract import load_prompt
from cfi.llm import LLM
from cfi.qa import parse_answer, run_path
from cfi.qa_eval import load_questions
from cfi.search import cached_index

# Cost limit per reply (§14). Five short claims need a few hundred tokens; the rest leaves room for thinking.
MAX_OUTPUT_TOKENS = 2000
TOP_K = 10  # reviews retrieved per question, the cut-off used to evaluate search (§10)


def build_prompt(system: str, prompt_name: str) -> str:
    """The shared rules, with the text that tells this system how it gets the reviews."""
    # str.replace, not str.format: the prompt contains JSON braces
    return (load_prompt(prompt_name)
            .replace("{{BUSINESS}}", config.BUSINESS)
            .replace("{{ACCESS}}", load_prompt(f"{prompt_name}_{system}").strip()))


def format_reviews(reviews: pd.DataFrame) -> str:
    return "\n".join(f"[{r.review_id}] {r.review}" for r in reviews.itertuples())


def top_reviews(question: str, reviews: pd.DataFrame, search) -> pd.DataFrame:
    """The TOP_K reviews closest to the question, best first. `search` is anything with rank(query) -> ids."""
    return reviews.set_index("review_id").loc[search.rank(question)[:TOP_K]].reset_index()


def answer_from_reviews(question: str, reviews: pd.DataFrame, prompt: str, llm: LLM, run: int = 1) -> dict:
    """Ask one question about the given reviews, in one call. Returns the record described in cfi.qa.

    API errors are not caught: a server problem must not be graded as a wrong answer. Re-running
    continues where it stopped, because finished questions come from the cache.
    """
    user = f"Reviews:\n{format_reviews(reviews)}\n\nQuestion: {question}"
    try:
        raw = llm.complete_json(prompt, user, run=run, max_tokens=MAX_OUTPUT_TOKENS)
        answer = parse_answer(raw)
    except json.JSONDecodeError as e:  # the model's own failure: keep its text and count it as broken
        raw = e.doc
        answer = {"status": "", "claims": [], "problems": [f"invalid JSON: {e}"]}
    return {
        **answer,
        "raw": raw,
        "seen_ids": [int(i) for i in reviews["review_id"]],
        "tool_counts": None,
        "tool_calls": [],
        **{key: llm.last_meta.get(key) for key in ("latency_s", "input_tokens", "output_tokens")},
    }


def run_questions(questions: pd.DataFrame, choose: Callable[[str], pd.DataFrame], prompt: str, llm: LLM,
                  run: int = 1) -> list[dict]:
    """Answer every question. `choose` gives the reviews to put in the prompt for a question."""
    records = []
    for i, q in enumerate(questions.itertuples(), 1):
        start = time.perf_counter()
        reviews = choose(q.question)
        search_s = time.perf_counter() - start  # close to 0 when the question's vector is already cached
        record = {"qa_id": q.qa_id, **answer_from_reviews(q.question, reviews, prompt, llm, run)}
        if record["latency_s"] is not None:
            record["latency_s"] = round(record["latency_s"] + search_s, 3)
        records.append(record)
        print(f"\n[{i}/{len(questions)}] {q.qa_id} {q.question}\n  {record['status'] or 'broken'}")
        for claim in record["claims"]:
            print(f"  - {claim['text']} {claim['review_ids']} {claim['counts'] or ''}")
        if record["problems"]:
            print(f"  problems: {record['problems']}")
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Answer the question set with one question answering system")
    parser.add_argument("--system", required=True, choices=["full", "rag"])
    parser.add_argument("--prompt", default="qa_v1")
    parser.add_argument("--split", default="dev", choices=["dev", "test"])
    parser.add_argument("--limit", type=int, help="only the first N questions (smoke test, not saved)")
    parser.add_argument("--run", type=int, default=1, help="repeat number: N > 1 asks again instead of reading run 1's cache")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")  # Arabic questions and answers

    llm = LLM()
    questions = load_questions(args.split).head(args.limit)
    reviews = load_business()
    if args.system == "rag":
        search = cached_index(reviews["review_id"].tolist(), reviews["review"].tolist())

        def choose(question: str) -> pd.DataFrame:
            return top_reviews(question, reviews, search)
    else:
        def choose(question: str) -> pd.DataFrame:
            return reviews
    records = run_questions(questions, choose, build_prompt(args.system, args.prompt), llm, args.run)
    if args.limit:
        print("\nSmoke test: nothing saved, but these answers are cached for the full run")
        return
    path = run_path(args.system, args.prompt, llm.model, args.split, args.run)
    path.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nWrote {path}")


if __name__ == "__main__":
    main()
