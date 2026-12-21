"""Tests for store.py on the three hand-made reviews in conftest.py.

The last test uses the real predictions file and is skipped when it has not been built
(data/ is not in git).
"""

import pytest

from cfi import store
from cfi.predictions import output_file


def ids(reviews):
    return [r["review_id"] for r in reviews]


# --- filtering ---------------------------------------------------------------------------------

def test_no_filter_returns_everything(reviews):
    assert ids(store.filter_reviews(reviews)) == [1, 2, 3]


def test_filter_by_sentiment(reviews):
    assert ids(store.filter_reviews(reviews, sentiment="negative")) == [2]


def test_topic_without_sign_matches_praise_and_complaint(reviews):
    assert ids(store.filter_reviews(reviews, topic="price")) == [1, 2]


def test_topic_with_sign_matches_only_that_sign(reviews):
    assert ids(store.filter_reviews(reviews, topic="price-")) == [2]


def test_filters_combine(reviews):
    assert ids(store.filter_reviews(reviews, split="test", topic="food")) == [2]
    assert ids(store.filter_reviews(reviews, sentiment="positive", split="test")) == []


def test_search_ignores_arabic_spelling_variants(reviews):
    # "وجبه" (with ه) finds the review written with ة
    assert ids(store.filter_reviews(reviews, q="وجبه")) == [2]


# --- one review --------------------------------------------------------------------------------

def test_get_review_found_and_missing(reviews):
    assert store.get_review(reviews, 2)["review_id"] == 2
    assert store.get_review(reviews, 99999) is None


def test_public_view_hides_gold_labels(reviews):
    assert "gold" not in store.public(reviews[0])
    assert "prediction" in store.public(reviews[0])


# --- summary -----------------------------------------------------------------------------------

def test_summary_counts(reviews):
    result = store.summary(reviews)
    assert result["total"] == 3
    assert result["sentiment"] == {"positive": 1, "negative": 1, "neutral": 1}
    assert result["topics"]["price"] == {"positive": 1, "negative": 1}
    assert result["topics"]["service"] == {"positive": 0, "negative": 0}  # every topic is listed
    assert result["reviews_with_topics"] == 2


def test_summary_of_nothing_is_zero():
    assert store.summary([])["sentiment"] == {"positive": 0, "negative": 0, "neutral": 0}


def test_top_quotes_per_topic(reviews):
    complaints = store.top_quotes(reviews, "negative")
    assert [(c["topic"], c["count"], c["quotes"]) for c in complaints] == [
        ("food", 1, ["الوجبة باردة"]),  # equal counts: topic list order (food before price)
        ("price", 1, ["غالي كتير"]),
    ]
    assert store.top_quotes(reviews, "positive") == []  # the fake praise review has no quotes


# --- quality -----------------------------------------------------------------------------------

def test_disagreements_say_what_differs(reviews):
    rows = {r["review_id"]: r["differs"] for r in store.disagreements(reviews)}
    assert rows == {2: ["topics"], 3: ["sentiment"]}


# --- the real file -----------------------------------------------------------------------------

@pytest.mark.skipif(not output_file().exists(), reason="predictions file not built")
def test_real_file_is_consistent():
    data = store.load()
    reviews = data["reviews"]
    result = store.summary(reviews)
    assert result["total"] == 256
    assert sum(result["sentiment"].values()) == 256
    assert len(store.filter_reviews(reviews, split="dev")) == 102
    assert len(store.filter_reviews(reviews, split="test")) == 154
    quality = store.quality(data)
    assert quality["metrics"]["test"]["n"] == 154



def test_search_follows_rank_then_filters_then_limit(reviews):
    def rank(query):
        return [3, 2, 99, 1]  # 99 is not a known review: ignored

    assert ids(store.search(reviews, "q", rank)) == [3, 2, 1]
    assert ids(store.search(reviews, "q", rank, split="test")) == [3, 2]
    assert ids(store.search(reviews, "q", rank, limit=1)) == [3]
