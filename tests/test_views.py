"""Tests for views.py: highlighting pieces and chart widths."""

from cfi.views import chart_rows, count_links, percent, segments, tag_diff

TEXT = "اكل طيب بس المكان مزدحم"


def span(evidence, sentiment):
    start = TEXT.find(evidence)
    return {"sentiment": sentiment, "span": [start, start + len(evidence)]}


def marked(pieces):
    """Only the highlighted pieces, as (text, sentiment)."""
    return [(p["text"], p["sentiment"]) for p in pieces if p["sentiment"]]


def test_no_evidence_gives_one_plain_piece():
    assert segments(TEXT, []) == [{"text": TEXT, "sentiment": None}]


def test_praise_and_complaint_are_marked():
    pieces = segments(TEXT, [span("اكل طيب", "positive"), span("المكان مزدحم", "negative")])
    assert marked(pieces) == [("اكل طيب", "positive"), ("المكان مزدحم", "negative")]


def test_pieces_always_rebuild_the_original_text():
    pieces = segments(TEXT, [span("اكل طيب", "positive"), span("المكان مزدحم", "negative")])
    assert "".join(p["text"] for p in pieces) == TEXT


def test_overlapping_quotes_of_the_same_sign_merge():
    pieces = segments(TEXT, [span("اكل طيب", "positive"), span("طيب بس", "positive")])
    assert marked(pieces) == [("اكل طيب بس", "positive")]


def test_overlap_of_praise_and_complaint_is_mixed():
    pieces = segments(TEXT, [span("اكل طيب", "positive"), span("طيب", "negative")])
    assert marked(pieces) == [("اكل ", "positive"), ("طيب", "mixed")]


def test_quote_without_span_is_ignored():
    assert segments(TEXT, [{"sentiment": "positive", "span": None}]) == [{"text": TEXT, "sentiment": None}]


def test_chart_rows_sorted_with_widths():
    rows = chart_rows({
        "food": {"positive": 10, "negative": 2},
        "place": {"positive": 1, "negative": 5},
        "other": {"positive": 0, "negative": 0},
    })
    assert [r["topic"] for r in rows] == ["food", "place"]  # most mentioned first, unused dropped
    assert rows[0]["positive_width"] == 100  # the largest count fills its side
    assert rows[1]["negative_width"] == 50


def test_tag_diff_marks_extra_and_missed_tags():
    result = tag_diff(["food+", "place+"], ["food+", "price+", "place-"])
    assert result == [
        {"tag": "food+", "status": "both"},
        {"tag": "place+", "status": "model_only"},   # same topic, opposite signs, side by side
        {"tag": "place-", "status": "label_only"},
        {"tag": "price+", "status": "label_only"},
    ]


def test_percent():
    assert percent(210, 256) == 82
    assert percent(0, 0) == 0


def test_count_links_open_the_reviews_they_count():
    links = count_links({"total": 9, "positive": 5, "price-": 2, "price+": 1, "price": 3})
    assert [link["href"] for link in links] == [
        "/reviews", "/reviews?sentiment=positive", "/reviews?topic=price&polarity=negative",
        "/reviews?topic=price&polarity=positive", "/reviews?topic=price"]
    assert links[2]["label"] == "2 complaining about price"
