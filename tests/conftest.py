"""Shared test data. pytest loads this file automatically and gives `reviews` / `data` to any test
that names them as an argument (a "fixture")."""

import pytest


def aspect(text, topic, sentiment, evidence):
    """An aspect with its evidence span computed from the text, as predictions.py does."""
    start = text.find(evidence)
    return {"topic": topic, "sentiment": sentiment, "evidence": evidence,
            "span": [start, start + len(evidence)]}


def make_review(review_id, split, text, sentiment, topics, gold_sentiment=None, gold_topics=None,
                quotes=()):
    """`quotes` are (topic, sentiment, evidence) triples that become aspects."""
    return {
        "review_id": review_id,
        "split": split,
        "text": text,
        "rating": 5,
        "prediction": {"sentiment": sentiment, "topics": topics, "problems": None,
                       "aspects": [aspect(text, *q) for q in quotes]},
        "gold": {"sentiment": gold_sentiment or sentiment,
                 "topics": topics if gold_topics is None else gold_topics, "unsure": False},
    }


@pytest.fixture
def reviews():
    """Three hand-made reviews whose right answers are easy to check by eye."""
    return [
        make_review(1, "dev", "اكل طيب واسعار رخيصة", "positive", ["food+", "price+"]),
        make_review(2, "test", "غالي كتير والوجبة باردة", "negative", ["food-", "price-"],
                    gold_topics=["price-"],
                    quotes=[("price", "negative", "غالي كتير"), ("food", "negative", "الوجبة باردة")]),
        make_review(3, "test", "عادي", "neutral", [], gold_sentiment="negative"),
    ]


@pytest.fixture
def data(reviews):
    """A fake predictions file around those reviews. The prompt name has no saved results."""
    return {"business": "Test", "prompt": "no_such_prompt", "model": "fake-model", "sources": [],
            "reviews": reviews}
