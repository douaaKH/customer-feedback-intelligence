"""Running a question answering system, with a fake model: no API calls, no review data."""

import json

import pandas as pd
import pytest

from cfi.qa import TOP_K
from cfi.qa_eval import evaluate_run
from cfi.qa_run import answer_from_reviews, answer_from_search, build_prompt, run_questions

REVIEWS = pd.DataFrame({"review_id": [7, 8], "review": ["الأكل طيب", "غالي"]})
QUESTIONS = pd.DataFrame([{"qa_id": "a", "type": "aspect", "language": "en", "question": "Is the food good?",
                           "expected_status": "answered", "gold_source": "tag:food"}])
GOLD = pd.DataFrame([{"review_id": 7, "sentiment": "positive", "tags": {"food+"}},
                     {"review_id": 8, "sentiment": "negative", "tags": {"price-"}}])


class FakeLLM:
    """Replies with a fixed text and keeps what it was sent."""

    def __init__(self, reply: str):
        self.reply, self.sent, self.last_meta = reply, [], {}

    def complete_json(self, system, user, run=1, max_tokens=None):
        self.sent.append((system, user))
        self.last_meta = {"cached": False, "latency_s": 1.5, "input_tokens": 100, "output_tokens": 20,
                          "reasoning_tokens": None}
        return json.loads(self.reply)


@pytest.mark.parametrize("system, name", [("full", "qa_v1"), ("rag", "qa_v1"), ("tools", "qa_v1"), ("tools", "qa_v2"),
                                          ("tools", "qa_v3")])
def test_prompt_placeholders_are_filled(system, name):
    prompt = build_prompt(system, name)
    assert "{{" not in prompt
    assert '"status": "answered"' in prompt  # the JSON example is intact


def test_every_review_and_the_question_are_sent():
    llm = FakeLLM('{"status": "no_answer", "claims": []}')
    run_questions(QUESTIONS, lambda q: answer_from_reviews(q, REVIEWS, "rules", llm))
    system, user = llm.sent[0]
    assert system == "rules"
    assert "[7] الأكل طيب\n[8] غالي" in user
    assert user.endswith("Question: Is the food good?")


def test_saved_record_can_be_evaluated():
    llm = FakeLLM('{"status": "answered", "claims": [{"text": "Yes.", "review_ids": [7], "counts": {"food+": 1}}]}')
    records = json.loads(json.dumps(run_questions(QUESTIONS, lambda q: answer_from_reviews(q, REVIEWS, "rules", llm))))  # as read back from the file
    overall = evaluate_run(records, QUESTIONS, GOLD, {})["overall"]
    assert overall["status_ok"] == overall["valid_citations"] == overall["counts_match_gold"] == [1, 1]
    assert overall["recall"] == 1 and overall["counts_match_tool"] is None
    assert (overall["latency_s"], overall["input_tokens"], overall["output_tokens"]) == (pytest.approx(1.5, abs=0.1), 100, 20)


def test_broken_json_is_recorded_not_raised():
    record = answer_from_reviews("Is the food good?", REVIEWS, "rules", FakeLLM('{"status": "answ'))
    assert record["status"] == "" and record["problems"]
    assert record["raw"] == '{"status": "answ'
    assert record["input_tokens"] == 100  # a broken reply still costs money


class FakeSearch:
    def __init__(self, ids):
        self.ids, self.queries = ids, []

    def rank(self, query):
        self.queries.append(query)
        return self.ids


def test_rag_sends_only_the_top_reviews_best_first():
    reviews = pd.DataFrame({"review_id": range(100, 130), "review": [f"review {i}" for i in range(100, 130)]})
    search = FakeSearch(list(range(129, 99, -1)))  # ranks the last review first
    llm = FakeLLM('{"status": "answered", "claims": [{"text": "Yes.", "review_ids": [129, 100]}]}')
    records = run_questions(QUESTIONS, lambda q: answer_from_search(q, reviews, search, "rules", llm))
    top = list(range(129, 129 - TOP_K, -1))
    assert search.queries == ["Is the food good?"]  # the question as typed
    assert records[0]["seen_ids"] == top
    user = llm.sent[0][1]
    assert user.startswith("Reviews:\n[129] review 129\n[128] review 128\n") and "[119]" not in user
    row = evaluate_run(records, QUESTIONS, GOLD, {})["per_question"][0]
    assert row["reviews_read"] == TOP_K
    assert row["invalid_ids"] == [100]  # a real review, but the model never received it
