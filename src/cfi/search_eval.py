"""Score a search system on eval/search_queries.csv against the hand labels (docs/experiments.md §10).

Ranking metrics, per query, on the top K results (no threshold):
- nDCG@10: relevant reviews earn more the higher they rank, divided by the best score possible for that
  query, so a query with 1 relevant review and one with 44 are both scored out of 1.
- Recall@10: share of the query's relevant reviews found in the top 10.
- MRR@10: 1 / rank of the first relevant review (0 if none in the top 10), averaged over queries.

Queries with no relevant review (type no_answer) are left out here; they belong to the threshold check.
Each metric is computed twice: `?` counted as not relevant (strict) and as relevant (lenient).

    uv run python -m cfi.search_eval --system bm25|bge-m3|gemini|hybrid [--split dev|test]
"""

import argparse
import json
import math
import sys

import pandas as pd

from cfi import config
from cfi.data import load_business
from cfi.embed import MODELS, Embedder
from cfi.evaluate import RESULTS_DIR
from cfi.labeling import _slug
from cfi.search import BM25, EmbeddingSearch, HybridSearch
from cfi.search_labeling import load_queries, search_gold_path

K = 10
METRICS = ["ndcg", "recall", "mrr"]


def ndcg_at_k(ranked: list[int], relevant: set[int], k: int = K) -> float:
    dcg = sum(1 / math.log2(rank + 2) for rank, rid in enumerate(ranked[:k]) if rid in relevant)
    ideal = sum(1 / math.log2(rank + 2) for rank in range(min(len(relevant), k)))
    return dcg / ideal


def recall_at_k(ranked: list[int], relevant: set[int], k: int = K) -> float:
    return len(relevant.intersection(ranked[:k])) / len(relevant)


def reciprocal_rank(ranked: list[int], relevant: set[int], k: int = K) -> float:
    for rank, rid in enumerate(ranked[:k], start=1):
        if rid in relevant:
            return 1 / rank
    return 0.0


def load_relevant(business: str = config.BUSINESS, lenient: bool = False) -> dict[str, set[int]]:
    """Relevant review ids per base query; `?` labels count only when lenient."""
    gold = pd.read_csv(search_gold_path(business))
    if not lenient:
        gold = gold[gold["unsure"] == 0]
    return gold.groupby("base_id")["review_id"].apply(set).to_dict()


def score_queries(queries: pd.DataFrame, rank, relevant: dict[str, set[int]]) -> pd.DataFrame:
    """One row per query string with its metrics; `rank(query) -> ranked review ids`."""
    rows = []
    for q in queries.itertuples():
        rel = relevant.get(q.base_id, set())
        if not rel:
            continue
        ranked = rank(q.query)
        first = next((i for i, rid in enumerate(ranked, start=1) if rid in rel), None)
        rows.append({
            "base_id": q.base_id, "split": q.split, "type": q.type, "style": q.style,
            "language": q.language, "query": q.query, "n_relevant": len(rel),
            "ndcg": ndcg_at_k(ranked, rel), "recall": recall_at_k(ranked, rel),
            "mrr": reciprocal_rank(ranked, rel), "first_relevant_rank": first,
        })
    return pd.DataFrame(rows)


def summarize(scores: pd.DataFrame) -> dict:
    """Mean of each metric overall, per language, per style and per language x style."""
    def means(df: pd.DataFrame) -> dict:
        return {m: round(float(df[m].mean()), 3) for m in METRICS} | {"n_queries": len(df)}

    return {
        "overall": means(scores),
        "by_language": {lang: means(g) for lang, g in scores.groupby("language")},
        "by_style": {style: means(g) for style, g in scores.groupby("style")},
        "by_language_style": {f"{lang}/{style}": means(g) for (lang, style), g in
                              scores.groupby(["language", "style"])},
    }


def build_system(name: str, business: str, queries: list[str]):
    """`rank(query) -> review ids`. Embedding systems embed reviews and queries up front, in batches.

    "hybrid" is BM25 + Gemini merged by Reciprocal Rank Fusion.
    """
    reviews = load_business(business).sort_values("review_id")
    ids, texts = reviews["review_id"].tolist(), reviews["review"].tolist()
    if name == "bm25":
        return BM25(ids, texts).rank
    embedder = Embedder("gemini" if name == "hybrid" else name)
    search = EmbeddingSearch(embedder, ids, texts)
    embedder.embed(queries)
    print(f"{embedder.model}: {embedder.new_texts} texts embedded, the rest from {embedder.cache_path.name}")
    if name == "hybrid":
        return HybridSearch(BM25(ids, texts), search).rank
    return search.rank


def print_report(name: str, split: str, results: dict, scores: pd.DataFrame) -> None:
    print(f"\nSearch {name} on {split} queries ({results['strict']['overall']['n_queries']} query strings)")
    print(f"{'':16}" + "".join(f"{m:>8}" for m in METRICS) + f"{'lenient nDCG':>15}")
    strict, lenient = results["strict"], results["lenient"]
    rows = [("overall", strict["overall"], lenient["overall"])]
    rows += [(k, v, lenient["by_language"][k]) for k, v in strict["by_language"].items()]
    rows += [(k, v, lenient["by_style"][k]) for k, v in strict["by_style"].items()]
    rows += [(k, v, lenient["by_language_style"][k]) for k, v in strict["by_language_style"].items()]
    for label, s, lz in rows:
        print(f"{label:16}" + "".join(f"{s[m]:8.3f}" for m in METRICS) + f"{lz['ndcg']:15.3f}")

    print("\nPer query (strict nDCG@10), worst first:")
    view = scores.sort_values(["ndcg", "base_id"])[["base_id", "language", "style", "n_relevant", "ndcg",
                                                    "first_relevant_rank", "query"]]
    print(view.to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="Score a search system on the search eval queries")
    parser.add_argument("--system", default="bm25", choices=["bm25", *MODELS, "hybrid"])
    parser.add_argument("--split", default="dev", choices=["dev", "test"])
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")  # Arabic queries in the report (Windows consoles default to cp1252)

    business = config.BUSINESS
    queries = load_queries()
    queries = queries[queries["split"] == args.split]
    rank = build_system(args.system, business, queries["query"].tolist())

    results, per_query = {"system": args.system, "split": args.split, "k": K}, {}
    for mode in ["strict", "lenient"]:
        scores = score_queries(queries, rank, load_relevant(business, lenient=mode == "lenient"))
        results[mode] = summarize(scores)
        per_query[mode] = scores
    strict = per_query["strict"]
    results["per_query"] = strict.astype(object).where(strict.notna(), None).to_dict(orient="records")

    print_report(args.system, args.split, results, per_query["strict"])
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"{_slug(business)}_search_{args.split}_{args.system}.json"
    path.write_text(json.dumps(results, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"\nSaved metrics to {path}")


if __name__ == "__main__":
    main()
