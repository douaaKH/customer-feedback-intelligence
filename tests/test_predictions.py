import json

from cfi.predictions import aspects_from_raw, find_span, split_tags, tags

TEXT = "اكل طيب بس المكان مزدحم"


def raw(*aspects, wrap=False):
    output = {"sentiment": "positive", "aspects": list(aspects)}
    return json.dumps([output] if wrap else output, ensure_ascii=False)


def aspect(topic, sentiment, evidence):
    return {"topic": topic, "sentiment": sentiment, "evidence": evidence}


def test_find_span_returns_offsets_of_verbatim_evidence():
    start, end = find_span(TEXT, "المكان مزدحم")
    assert TEXT[start:end] == "المكان مزدحم"


def test_find_span_is_none_when_evidence_is_not_verbatim():
    assert find_span(TEXT, "المكان مزدحم جدا") is None
    assert find_span(TEXT, "") is None


def test_exact_repeats_are_removed_but_other_evidence_is_kept():
    result = aspects_from_raw(
        raw(aspect("food", "positive", "اكل طيب"), aspect("food", "positive", "اكل طيب"),
            aspect("food", "positive", "طيب")),
        TEXT,
    )
    assert [a["evidence"] for a in result] == ["اكل طيب", "طيب"]
    assert tags(result) == ["food+"]


def test_invalid_aspects_are_dropped():
    result = aspects_from_raw(
        raw(aspect("overall", "positive", "اكل طيب"), aspect("place", "neutral", "المكان"),
            aspect("place", "negative", "المكان مزدحم")),
        TEXT,
    )
    assert tags(result) == ["place-"]


def test_list_wrapped_output_is_accepted():
    assert tags(aspects_from_raw(raw(aspect("food", "positive", "اكل طيب"), wrap=True), TEXT)) == ["food+"]


def test_failed_call_gives_no_aspects():
    assert aspects_from_raw("null", TEXT) == []
    assert aspects_from_raw("not json", TEXT) == []


def test_split_tags_handles_empty_gold():
    assert split_tags(float("nan")) == []
    assert split_tags("price+;food+") == ["food+", "price+"]
