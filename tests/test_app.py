"""Tests for app.py: send requests to the app the way a browser would, without starting a server.

`TestClient` talks to the app directly in memory. Each test checks the status code (200 = OK,
404 = not found, 422 = invalid filter) and the data that comes back.
"""

import pytest
from fastapi.testclient import TestClient

from cfi.app import create_app


@pytest.fixture
def client(data):
    return TestClient(create_app(data))


def ids(response):
    return [r["review_id"] for r in response.json()["reviews"]]


def test_summary(client):
    response = client.get("/api/summary")
    assert response.status_code == 200
    body = response.json()
    assert body["total"] == 3
    assert body["sentiment"] == {"positive": 1, "negative": 1, "neutral": 1}
    assert body["model"] == "fake-model"


def test_summary_for_one_split(client):
    assert client.get("/api/summary?split=test").json()["total"] == 2


def test_reviews_without_filters(client):
    response = client.get("/api/reviews")
    assert response.status_code == 200
    assert response.json()["count"] == 3


def test_reviews_never_include_gold_labels(client):
    assert all("gold" not in r for r in client.get("/api/reviews").json()["reviews"])
    assert "gold" not in client.get("/api/reviews/1").json()


def test_topic_and_polarity_filters(client):
    assert ids(client.get("/api/reviews?topic=price")) == [1, 2]
    assert ids(client.get("/api/reviews?topic=price&polarity=negative")) == [2]
    assert ids(client.get("/api/reviews?sentiment=positive&split=test")) == []


def test_arabic_text_search(client):
    assert ids(client.get("/api/reviews", params={"q": "وجبه"})) == [2]


def test_invalid_filters_are_rejected(client):
    assert client.get("/api/reviews?sentiment=happy").status_code == 422
    assert client.get("/api/reviews?topic=parking").status_code == 422
    assert client.get("/api/reviews?polarity=negative").status_code == 422  # polarity without topic


def test_one_review_found_and_missing(client):
    assert client.get("/api/reviews/2").json()["review_id"] == 2
    assert client.get("/api/reviews/99999").status_code == 404


def test_overview_page(client):
    response = client.get("/")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    page = response.text
    assert "3</span>reviews" in page  # total tile
    assert "غالي كتير" in page  # a complaint quote
    assert "/reviews?topic=price&polarity=negative" in page  # link to the filtered reviews


def test_reviews_page_lists_everything(client):
    response = client.get("/reviews")
    assert response.status_code == 200
    assert "3 reviews" in response.text


def test_reviews_page_filters(client):
    page = client.get("/reviews?topic=price&polarity=negative").text
    assert "1 review<" in page
    assert '<option value="price" selected' in page  # the form remembers the choice


def test_reviews_page_treats_empty_and_odd_values_as_all(client):
    # an empty form field means "all"; an unknown value is ignored instead of giving an error
    assert "3 reviews" in client.get("/reviews?sentiment=&topic=&split=&q=").text
    assert "3 reviews" in client.get("/reviews?sentiment=happy&polarity=negative").text


def test_reviews_page_highlights_evidence(client):
    page = client.get("/reviews?sentiment=negative").text
    assert '<mark class="negative-bg">غالي كتير</mark>' in page
    assert '<mark class="negative-bg">الوجبة باردة</mark>' in page


def test_reviews_page_search(client):
    assert "1 review<" in client.get("/reviews", params={"q": "وجبه"}).text


def test_quality_page_lists_disagreements(client):
    response = client.get("/quality")
    assert response.status_code == 200
    page = response.text
    assert "2 of 3 reviews differ" in page
    assert "No saved scores" in page  # the fake prompt has no results files
    assert "label only" not in page  # review 2: the label is a subset of the model's tags
    assert "model only" in page  # review 2: the model added food−


def test_quality_page_split_filter(client):
    assert "0 shown" in client.get("/quality?split=dev").text  # both disagreements are in test
    assert "2 shown" in client.get("/quality?split=test").text
    assert "2 shown" in client.get("/quality?split=oops").text  # unknown value: all


def test_stylesheet_is_public(client):
    assert client.get("/static/style.css").status_code == 200


def test_quality_has_disagreements_and_gold(client):
    body = client.get("/api/quality").json()
    assert [r["review_id"] for r in body["disagreements"]] == [2, 3]
    assert body["disagreements"][0]["gold"]["topics"] == ["price-"]
    assert body["metrics"] == {"dev": None, "test": None}  # no saved results for the fake prompt
