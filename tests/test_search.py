import math

import pandas as pd
import pytest

from cfi.search import BM25, reciprocal_rank_fusion, tokenize
from cfi.search_eval import ndcg_at_k, recall_at_k, reciprocal_rank, score_queries, summarize


def test_tokenize_normalizes_and_strips_article():
    assert tokenize("الشاورمة طيبة") == ["شاورمه", "طيبه"]
    assert tokenize("وبالخدمة، للمطعم!") == ["خدمه", "مطعم"]
    assert tokenize("ال لا") == ["ال", "لا"]  # too short to strip


def test_bm25_ranks_matching_reviews_and_drops_the_rest():
    bm25 = BM25([1, 2, 3], ["الاكل طيب", "شاورما طيبة كتير شاورما", "خدمة سيئة"])
    assert bm25.rank("الشاورما") == [2]
    assert bm25.rank("akel tayeb") == []
    assert bm25.rank("اكل طيب")[0] == 1  # both words beat one


def test_bm25_rare_word_outweighs_common_word():
    texts = ["طيب", "طيب", "طيب", "طيب فلافل", "طيب كتير"]
    bm25 = BM25(range(5), texts)
    assert bm25.rank("فلافل طيب")[0] == 3


def test_ndcg_perfect_and_order():
    assert ndcg_at_k([5, 6, 7], {5}) == 1
    assert ndcg_at_k([6, 5], {5}) == pytest.approx(1 / math.log2(3))
    assert ndcg_at_k([5, 6], {5, 6}) == 1
    assert ndcg_at_k([], {5}) == 0


def test_ndcg_ideal_is_capped_at_k():
    ranked = list(range(10))
    assert ndcg_at_k(ranked, set(range(44))) == 1  # 10 relevant in the top 10 is the best possible


def test_recall_and_reciprocal_rank():
    assert recall_at_k([1, 2, 3], {2, 9}) == 0.5
    assert reciprocal_rank([1, 2, 3], {3}) == pytest.approx(1 / 3)
    assert reciprocal_rank(list(range(20)), {15}) == 0  # beyond the top 10


def test_score_queries_skips_no_answer_and_summarizes():
    queries = pd.DataFrame([
        {"base_id": "q01", "split": "dev", "type": "aspect", "style": "keyword", "language": "ar", "query": "a"},
        {"base_id": "q01", "split": "dev", "type": "aspect", "style": "keyword", "language": "en", "query": "b"},
        {"base_id": "q17", "split": "dev", "type": "no_answer", "style": "keyword", "language": "ar", "query": "c"},
    ])
    rankings = {"a": [1, 2], "b": [3]}
    scores = score_queries(queries, lambda q: rankings.get(q, []), {"q01": {1}})
    assert list(scores["query"]) == ["a", "b"]
    assert scores["first_relevant_rank"].isna().tolist() == [False, True]
    summary = summarize(scores)
    assert summary["overall"] == {"ndcg": 0.5, "recall": 0.5, "mrr": 0.5, "n_queries": 2}
    assert summary["by_language"]["en"]["ndcg"] == 0


def test_rrf_rewards_agreement_and_keeps_one_sided_hits():
    fused = reciprocal_rank_fusion([[1, 2], [2, 3, 4]], k=60)
    assert fused[0] == 2  # ranked by both
    assert set(fused) == {1, 2, 3, 4}
    assert fused.index(1) < fused.index(3)  # rank 1 in one list beats rank 2 in another
