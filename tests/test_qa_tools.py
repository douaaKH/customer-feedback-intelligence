"""System C with a scripted model and a fake search: no API calls, no review data."""

import json

import pandas as pd
import pytest

from cfi.qa import COUNT_KEYS
from cfi.qa_eval import evaluate_run
from cfi.qa_tools import MAX_TAG_REVIEWS, MAX_TOOL_CALLS, SUMMARY_KEYS, Tools, answer_with_tools


def review(i, sentiment, *topics):
    return {"review_id": i, "text": f"review {i}", "split": "test", "rating": 5,
            "prediction": {"sentiment": sentiment, "topics": list(topics)},
            "gold": {"sentiment": "GOLD", "topics": []}}


REVIEWS = [review(i, "positive", "food+") for i in range(1, 26)] + [review(30, "negative", "price-", "price+")]


class FakeSearch:
    def rank(self, query):
        return [r["review_id"] for r in reversed(REVIEWS)]


def ask(name, _id="c1", **arguments):
    return {"id": _id, "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)},
            "extra_content": {"google": {"thought_signature": "abc"}}}


def calls(*tool_calls):
    return {"role": "assistant", "tool_calls": list(tool_calls)}


def final(**answer):
    return {"role": "assistant", "content": json.dumps(answer)}


class ScriptedLLM:
    """Replies with the given messages in order and keeps what it was sent."""

    def __init__(self, *replies):
        self.replies, self.sent, self.choices, self.last_meta = list(replies), [], [], {}

    def chat(self, messages, tools, tool_choice="auto", run=1, max_tokens=None):
        self.sent.append(list(messages))
        self.choices.append(tool_choice)
        self.last_meta = {"latency_s": 1.0, "input_tokens": 100, "output_tokens": 10}
        return self.replies.pop(0)


def answer(llm):
    return answer_with_tools("How is the food?", REVIEWS, FakeSearch(), "rules", llm)


def test_summary_counts_come_from_the_predictions():
    assert set(SUMMARY_KEYS) == COUNT_KEYS
    out = Tools(REVIEWS, FakeSearch()).run("summary", "{}")
    assert (out["total"], out["positive"], out["food+"], out["price"], out["price-"]) == (26, 25, 25, 1, 1)


def test_tag_gives_the_full_count_but_at_most_20_texts():
    tools = Tools(REVIEWS, FakeSearch())
    out = tools.run("reviews_by_tag", '{"tag": "food+"}')
    assert out["count"] == 25 and len(out["reviews"]) == MAX_TAG_REVIEWS
    assert out["reviews"][0] == {"review_id": 1, "text": "review 1"}  # no gold label, split or rating
    assert tools.counts == {"food+": 25} and len(tools.seen_ids) == 20


@pytest.mark.parametrize("name, arguments", [
    ("reviews_by_tag", '{"tag": "parking-"}'), ("reviews_by_tag", "{}"), ("search", '{"query": " "}'),
    ("search", "not json"), ("search", "[1]"), ("delete_reviews", "{}")])
def test_bad_requests_return_an_error_to_the_model(name, arguments):
    tools = Tools(REVIEWS, FakeSearch())
    assert "error" in tools.run(name, arguments)
    assert "error" in tools.calls[0] and tools.seen_ids == [] and tools.counts == {}


def test_the_model_gets_tool_results_and_the_record_adds_everything_up():
    llm = ScriptedLLM(
        calls(ask("reviews_by_tag", tag="food+"), ask("search", "c2", query="طيب")),
        final(status="answered", claims=[{"text": "25 reviews praise the food.", "review_ids": [1, 30, 24],
                                          "counts": {"food+": 25}}]))
    record = answer(llm)
    assert [m["role"] for m in llm.sent[0]] == ["system", "user"]
    assistant, first, second = llm.sent[1][2:]
    assert assistant["tool_calls"][0]["extra_content"]["google"]["thought_signature"] == "abc"
    assert (first["tool_call_id"], second["tool_call_id"]) == ("c1", "c2")
    assert json.loads(first["content"])["count"] == 25
    assert [c["name"] for c in record["tool_calls"]] == ["reviews_by_tag", "search"]
    assert len(record["seen_ids"]) == len(set(record["seen_ids"])) == 26  # 20 by tag + 10 by search, 4 in both
    assert (record["input_tokens"], record["output_tokens"]) == (200, 20) and record["latency_s"] >= 2

    questions = pd.DataFrame([{"qa_id": "a", "type": "aspect", "language": "en", "question": "How is the food?",
                               "expected_status": "answered", "gold_source": "tag:food"}])
    gold = pd.DataFrame([{"review_id": i, "sentiment": "positive", "tags": {"food+"}} for i in range(1, 25)])
    records = json.loads(json.dumps([{"qa_id": "a", **record}]))
    overall = evaluate_run(records, questions, gold, {})["overall"]
    assert overall["counts_match_tool"] == [1, 1] and overall["counts_match_gold"] == [0, 1]
    assert overall["valid_citations"] == [3, 3] and overall["tool_calls"] == 2


def test_calls_stop_at_the_limit():
    many = [ask("search", f"c{i}", query="x") for i in range(MAX_TOOL_CALLS + 2)]
    llm = ScriptedLLM(calls(*many), final(status="no_answer", claims=[]))
    record = answer(llm)
    assert len(record["tool_calls"]) == MAX_TOOL_CALLS
    results = [m["content"] for m in llm.sent[1] if m["role"] == "tool"]
    assert len(results) == len(many)  # the API expects a result for every request, also the refused ones
    assert "limit" in results[-1]
    assert llm.choices == ["auto", "none"]


def test_off_topic_needs_no_tool():
    record = answer(ScriptedLLM(final(status="off_topic", claims=[])))
    assert (record["status"], record["tool_calls"], record["seen_ids"], record["tool_counts"]) == ("off_topic", [], [], {})


@pytest.mark.parametrize("message", [{"role": "assistant"}, {"role": "assistant", "content": "Sure! {"}])
def test_broken_final_reply_is_recorded(message):
    record = answer(ScriptedLLM(message, message))  # exactly one retry: a third call would fail here
    assert record["status"] == "" and len(record["problems"]) == 2


def test_invalid_json_is_asked_for_once_more():
    llm = ScriptedLLM(calls(ask("search", query="x")), {"role": "assistant", "content": '{"status": "\\u0x"}'},
                      final(status="answered", claims=[{"text": "Good.", "review_ids": [30], "counts": {}}]))
    record = answer(llm)
    assert record["status"] == "answered" and record["claims"][0]["review_ids"] == [30]
    assert len(record["problems"]) == 1 and record["problems"][0].startswith("retried after invalid JSON")
    assert llm.sent[2][:-1] == llm.sent[1] and llm.sent[2][-1]["role"] == "user"  # same conversation, one more line
    assert llm.choices == ["auto", "auto", "none"] and record["input_tokens"] == 300


def test_valid_json_is_never_retried():
    llm = ScriptedLLM(final(status="answered", claims=[]))  # valid JSON with a format problem
    assert "answered without claims" in answer(llm)["problems"] and len(llm.sent) == 1
