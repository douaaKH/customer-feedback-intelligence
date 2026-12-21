"""Scoring code checked on tiny examples worked out by hand (the numbers are in the comments)."""

import json

import pandas as pd
import pytest

from cfi.evaluate import check_evidence, evaluate, rating_to_sentiment, set_prf, tag_set


def test_set_prf_counts_review_tag_pairs():
    gold = [{"food+", "service-"}, {"price+"}]
    pred = [{"food+"}, {"price-"}]
    m = set_prf(gold, pred)
    # right: food+ (1); extra: price- (1); missed: service-, price+ (2)
    assert m["precision"] == pytest.approx(1 / 2)
    assert m["recall"] == pytest.approx(1 / 3)
    assert m["f1"] == pytest.approx(2 * (1 / 2) * (1 / 3) / (1 / 2 + 1 / 3))  # 0.4
    assert (m["support"], m["predicted"]) == (3, 2)


def test_set_prf_with_nothing_to_find_is_zero_not_an_error():
    assert set_prf([set()], [set()])["f1"] == 0.0


def test_tag_set_drops_repeats_and_empty_parts():
    assert tag_set("food+;food+") == {"food+"}
    assert tag_set("") == set()
    assert tag_set("food+;;price-") == {"food+", "price-"}


def test_rating_to_sentiment():
    assert [rating_to_sentiment(r) for r in [1, 2, 3, 4, 5]] == [
        "negative", "negative", "neutral", "positive", "positive",
    ]


def raw(aspects, wrap=False):
    output = {"sentiment": "positive", "aspects": aspects}
    return json.dumps([output] if wrap else output, ensure_ascii=False)


def aspect(evidence):
    return {"topic": "food", "sentiment": "positive", "evidence": evidence}


def test_check_evidence_levels():
    df = pd.DataFrame([
        {"review_id": 1, "review": "الأكل طيب والخدمة بطيئة",
         "raw": raw([aspect("الأكل طيب"), aspect("الخدمه بطيئه"), aspect("غالي")])},
        {"review_id": 2, "review": "تمام", "raw": ""},  # failed call: nothing to check
        {"review_id": 3, "review": "تمام", "raw": raw([aspect("تمام")], wrap=True)},
    ])
    levels = [(c["review_id"], c["level"]) for c in check_evidence(df)]
    assert levels == [(1, "exact"), (1, "normalized"), (1, "not_found"), (3, "exact")]


def test_evaluate_on_three_reviews():
    df = pd.DataFrame([
        {"review_id": 1, "review": "الأكل طيب والخدمة بطيئة", "rating": 4,
         "sentiment_gold": "positive", "sentiment_pred": "positive",
         "topics_gold": "food+;speed-", "topics_pred": "food+;service-",
         "raw": raw([aspect("الأكل طيب"), aspect("الخدمه بطيئه")]), "problems": ""},
        {"review_id": 2, "review": "غالي شوي", "rating": 2,
         "sentiment_gold": "negative", "sentiment_pred": "neutral",
         "topics_gold": "price-", "topics_pred": "price+",
         "raw": raw([aspect("غالي كتير")]), "problems": ""},
        {"review_id": 3, "review": "تمام", "rating": 5,
         "sentiment_gold": "positive", "sentiment_pred": "positive",
         "topics_gold": "", "topics_pred": "",
         "raw": raw([], wrap=True), "problems": "output wrapped in a list"},
    ])
    r = evaluate(df)

    assert r["n"] == 3
    assert r["sentiment"]["llm"]["accuracy"] == pytest.approx(2 / 3)
    assert r["sentiment"]["baseline_rating"]["accuracy"] == 1.0  # 4, 2, 5 stars match the gold here

    topics = r["topics"]
    # with polarity: right food+ (1); extra service-, price+ (2); missed speed-, price- (2)
    assert topics["with_polarity"]["f1"] == pytest.approx(1 / 3)
    # topic only: right food, price (2); extra service (1); missed speed (1)
    assert topics["topic_only"]["f1"] == pytest.approx(2 / 3)
    assert topics["exact_match"] == pytest.approx(1 / 3)  # only review 3 (both empty)
    assert topics["no_topic_correctly_empty"] == 1.0
    assert topics["macro_f1"] is None  # no topic has 5 gold tags
    assert topics["per_topic"]["food"]["f1"] == 1.0
    assert topics["per_topic"]["speed"]["recall"] == 0.0

    assert r["format"]["reviews_with_problems"] == 1
    assert r["format"]["evidence"] == {"exact": 1, "normalized": 1, "not_found": 1}
