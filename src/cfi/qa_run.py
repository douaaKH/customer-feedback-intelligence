"""Run a question answering system on the question set and save its answers (docs/experiments.md §15).

The three systems share the prompt rules and the answer format; they differ in how the model gets reviews:

    full  (A)   every review is in the prompt
    rag   (B)   the 10 reviews that search by meaning ranks first for the question as typed
    tools (C)   none at first: the model asks for counts, reviews by tag or a search (cfi.qa_tools)

    uv run python -m cfi.qa_run --system full|rag|tools --prompt qa_v1 [--split dev|test] [--limit N] [--run N]
"""

import argparse
import json
import sys
import time
from collections.abc import Callable

import pandas as pd

from cfi import config, store
from cfi.data import load_business
from cfi.extract import load_prompt
from cfi.llm import LLM
from cfi.qa import MAX_OUTPUT_TOKENS, SYSTEMS, TOP_K, parse_answer, run_path
from cfi.qa_eval import load_questions
from cfi.qa_tools import answer_with_tools
from cfi.search import cached_index


def build_prompt(system: str, prompt_name: str, business: str = config.BUSINESS) -> str:
    """The shared rules, with the text that tells this system how it gets the reviews."""
    # str.replace, not str.format: the prompt contains JSON braces
    return (load_prompt(prompt_name)
            .replace("{{BUSINESS}}", business)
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


def answer_from_search(question: str, reviews: pd.DataFrame, search, prompt: str, llm: LLM, run: int = 1) -> dict:
    """Ask one question about the reviews found by search. The search time is added to the latency."""
    start = time.perf_counter()
    found = top_reviews(question, reviews, search)
    search_s = time.perf_counter() - start  # close to 0 when the question's vector is already cached
    record = answer_from_reviews(question, found, prompt, llm, run)
    if record["latency_s"] is not None:
        record["latency_s"] = round(record["latency_s"] + search_s, 3)
    return record


def run_questions(questions: pd.DataFrame, answer: Callable[[str], dict]) -> list[dict]:
    """Answer every question with one system: `answer` turns a question into its record."""
    records = []
    for i, q in enumerate(questions.itertuples(), 1):
        record = {"qa_id": q.qa_id, **answer(q.question)}
        records.append(record)
        print(f"\n[{i}/{len(questions)}] {q.qa_id} {q.question}\n  {record['status'] or 'broken'}")
        for call in record["tool_calls"]:
            print(f"  tool: {call['name']} {call['arguments']} {call.get('error', '')}")
        for claim in record["claims"]:
            print(f"  - {claim['text']} {claim['review_ids']} {claim['counts'] or ''}")
        if record["problems"]:
            print(f"  problems: {record['problems']}")
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Answer the question set with one question answering system")
    parser.add_argument("--system", required=True, choices=SYSTEMS)
    parser.add_argument("--prompt", default="qa_v1")
    parser.add_argument("--split", default="dev", choices=["dev", "test"])
    parser.add_argument("--limit", type=int, help="only the first N questions (smoke test, not saved)")
    parser.add_argument("--run", type=int, default=1, help="repeat number: N > 1 asks again instead of reading run 1's cache")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")  # Arabic questions and answers

    llm = LLM()
    questions = load_questions(args.split).head(args.limit)
    prompt = build_prompt(args.system, args.prompt)
    reviews = load_business()
    if args.system == "full":
        def answer(question: str) -> dict:
            return answer_from_reviews(question, reviews, prompt, llm, args.run)
    else:
        search = cached_index(reviews["review_id"].tolist(), reviews["review"].tolist())
        predictions = store.load()["reviews"] if args.system == "tools" else None

        def answer(question: str) -> dict:
            if predictions is None:
                return answer_from_search(question, reviews, search, prompt, llm, args.run)
            return answer_with_tools(question, predictions, search, prompt, llm, args.run)
    records = run_questions(questions, answer)
    if args.limit:
        print("\nSmoke test: nothing saved, but these answers are cached for the full run")
        return
    path = run_path(args.system, args.prompt, llm.model, args.split, args.run)
    path.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nWrote {path}")


if __name__ == "__main__":
    main()
