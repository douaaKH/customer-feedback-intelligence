"""Reading the model's JSON reply, and the Arabic normalization used for evidence checks."""

from cfi.extract import parse_output
from cfi.text import normalize


def test_parse_output_converts_aspects_to_tags():
    out = parse_output({
        "sentiment": "negative",
        "aspects": [
            {"topic": "food", "sentiment": "positive", "evidence": "طيب"},
            {"topic": "speed", "sentiment": "negative", "evidence": "بطيء"},
        ],
    })
    assert out == {"sentiment": "negative", "topics": "food+;speed-", "problems": ""}


def test_parse_output_accepts_a_list_wrapped_object_but_records_it():
    out = parse_output([{"sentiment": "positive", "aspects": []}])
    assert out["sentiment"] == "positive"
    assert out["problems"] == "output wrapped in a list"


def test_parse_output_drops_invalid_parts_and_records_them():
    out = parse_output({
        "sentiment": "mixed",
        "aspects": [
            {"topic": "food", "sentiment": "positive"},
            {"topic": "parking", "sentiment": "negative"},  # not one of our topics
            {"topic": "price", "sentiment": "neutral"},  # aspects are only + or -
            "food+",  # not an object
        ],
    })
    assert out["sentiment"] == ""
    assert out["topics"] == "food+"
    assert out["problems"].count(";") == 3  # 4 problems: sentiment and 3 aspects


def test_parse_output_never_raises_on_a_wrong_shape():
    out = parse_output("not an object")
    assert out["topics"] == ""
    assert "not a JSON object" in out["problems"]


def test_normalize_unifies_spelling_variants():
    assert normalize("أإآ") == "ااا"
    assert normalize("خدمة") == "خدمه"
    assert normalize("على") == "علي"
    assert normalize("شُكْراً") == "شكرا"  # diacritics
    assert normalize("طيـــب") == "طيب"  # tatweel
    assert normalize("  الخدمة \n ممتازة ") == "الخدمه ممتازه"


def test_normalize_keeps_different_words_different():
    assert normalize("طيب") != normalize("غالي")
    assert normalize("Good food") == "Good food"  # no lowercasing: only Arabic variants
