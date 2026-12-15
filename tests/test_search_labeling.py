import pandas as pd

from cfi.search_labeling import hints, to_pairs, validate

IDS = ["q01", "q02", "q07", "q15", "q16"]


def test_hints_from_gold_topics_either_sign():
    assert hints("كلام عام", "price+", IDS) == "q02"
    assert hints("كلام عام", "service-;price-", IDS) == "q01 q02"


def test_hints_from_words_after_normalization():
    assert hints("الشاورمة طيبة", "", IDS) == "q07"
    assert hints("ديلفري سريع ومرتب", "", IDS) == "q15"
    assert hints("نظيف عأئلي", "", IDS) == "q16"


def test_no_hints():
    assert hints("ممتاز", "", IDS) == ""


def labels(**columns):
    return pd.DataFrame({"review_id": ["1", "2", "3"], **columns})


def test_validate_accepts_marks_and_blanks():
    assert validate(labels(q01=["1", "?", ""], q02=["", "", ""]), ["q01", "q02"]) == []


def test_validate_reports_bad_marks_and_missing_columns():
    problems = validate(labels(q01=["x", "", ""]), ["q01", "q02"])
    assert any("q02" in p for p in problems)
    assert any("review_id 1, q01" in p for p in problems)


def test_pairs_keep_only_marked_reviews_with_unsure_flag():
    pairs = to_pairs(labels(q01=["1", "", "?"], q02=["", "", ""]), ["q01", "q02"])
    assert pairs.to_dict("records") == [
        {"base_id": "q01", "review_id": 1, "unsure": 0},
        {"base_id": "q01", "review_id": 3, "unsure": 1},
    ]
