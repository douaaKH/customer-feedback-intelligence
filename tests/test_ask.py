"""The question box: limits, checks on the answer, saved answers and the two addresses. A fake model
replaces Gemini, so nothing here calls the API."""

import json

import pytest
from fastapi.testclient import TestClient

from cfi import ask as ask_module
from cfi import config
from cfi import llm as llm_module
from cfi.app import EXAMPLE_QUESTIONS, create_app
from cfi.ask import DAY, MINUTE, PER_VISITOR_DAY, PER_VISITOR_MINUTE, AskError, Limits, to_answer
from cfi.llm import LLM
from cfi.qa_eval import load_questions


class FakeLLM:
    """Plays a fixed list of messages, then starts again. `calls` counts the requests."""

    last_meta = {"latency_s": 1.0, "input_tokens": 10, "output_tokens": 5}  # noqa: RUF012

    def __init__(self, *messages):
        self.messages, self.calls = messages, 0

    def chat(self, messages, tools, tool_choice="auto", run=1, max_tokens=None):
        message = self.messages[self.calls % len(self.messages)]
        self.calls += 1
        if isinstance(message, Exception):
            raise message
        return message


def tool(name, **arguments):
    call = {"id": "1", "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}
    return {"role": "assistant", "tool_calls": [call]}


def reply(status, *claims):
    return {"role": "assistant", "content": json.dumps({"status": status, "claims": list(claims)})}


PRICES = tool("reviews_by_tag", tag="price-")  # returns review 2, count 1
GOOD = {"text": "One review complains about prices.", "review_ids": [2], "counts": {"price-": 1}}


@pytest.fixture
def make_client(data):
    def make(llm, **kwargs):
        return TestClient(create_app(data, rank=lambda query: [3, 1, 2], make_llm=lambda: llm, **kwargs))
    return make


def post(client, question="How are the prices?"):
    return client.post("/api/ask", json={"question": question})


# --- the answer and its checks ---------------------------------------------------------------------


def test_supported_answer(make_client):
    body = post(make_client(FakeLLM(PRICES, reply("answered", GOOD)))).json()
    assert body == {"status": "answered", "message": None, "claims": [GOOD], "removed": 0}


@pytest.mark.parametrize("bad", [
    {"text": "Cites a review never received.", "review_ids": [2, 1], "counts": {}},
    {"text": "Wrong count.", "review_ids": [2], "counts": {"price-": 7}},
    {"text": "Count that no tool returned.", "review_ids": [2], "counts": {"food-": 1}},
    {"text": "No evidence.", "review_ids": [], "counts": {}},
])
def test_unsupported_claim_is_removed(make_client, bad):
    body = post(make_client(FakeLLM(PRICES, reply("answered", GOOD, bad)))).json()
    assert body["claims"] == [GOOD]
    assert body["removed"] == 1


def test_answer_without_any_tool_call_is_not_shown(make_client):
    """The worst error of the test run (§18): a summary written without reading anything."""
    body = post(make_client(FakeLLM(reply("answered", {**GOOD, "review_ids": []})))).json()
    assert body["status"] == "unverified"
    assert body["claims"] == [] and body["message"]


def test_refusals_get_a_fixed_sentence(make_client):
    assert "could not find" in post(make_client(FakeLLM(reply("no_answer")))).json()["message"]
    assert post(make_client(FakeLLM(reply("off_topic")))).json()["message"] == (
        "I can only answer questions about Test's reviews.")


def test_reply_that_is_not_json_is_unverified():
    record = {"status": "", "claims": [], "seen_ids": [], "tool_counts": {}}
    assert to_answer(record, "Test")["status"] == "unverified"


# --- limits and saved answers ----------------------------------------------------------------------


def test_minute_limit_then_free_again():
    now = [0.0]
    limits = Limits(clock=lambda: now[0])
    for _ in range(PER_VISITOR_MINUTE):
        limits.take("a")
    with pytest.raises(AskError) as e:
        limits.take("a")
    assert e.value.status == 429
    limits.take("b")  # another visitor is not affected
    now[0] = MINUTE
    limits.take("a")


def test_day_limit_per_visitor():
    now = [0.0]
    limits = Limits(clock=lambda: now[0])
    for i in range(PER_VISITOR_DAY):
        now[0] = i * MINUTE
        limits.take("a")
    now[0] += MINUTE
    with pytest.raises(AskError, match="per day"):
        limits.take("a")
    now[0] = DAY
    limits.take("a")


def test_total_limit_covers_all_visitors(monkeypatch):
    monkeypatch.setattr(ask_module, "TOTAL_DAY", 2)
    limits = Limits(clock=lambda: 0.0)
    limits.take("a")
    limits.take("b")
    with pytest.raises(AskError, match="today"):
        limits.take("c")


def test_same_question_is_free(make_client):
    llm = FakeLLM(PRICES, reply("answered", GOOD))
    client = make_client(llm)
    for _ in range(PER_VISITOR_MINUTE + 3):  # more than the limit: saved answers do not count
        assert post(client, "How are  the PRICES? ").status_code == 200
    assert llm.calls == 2


def test_unverified_answer_is_not_saved(make_client):
    llm = FakeLLM(reply("answered"))
    client = make_client(llm)
    post(client)
    post(client)
    assert llm.calls == 2


def test_saved_answers_are_bounded(make_client, monkeypatch):
    monkeypatch.setattr(ask_module, "SAVED_ANSWERS", 1)
    llm = FakeLLM(reply("no_answer"))
    client = make_client(llm)
    for question in ("one", "two", "one"):
        post(client, question)
    assert llm.calls == 3


def test_limit_reached_over_http(make_client):
    llm = FakeLLM(reply("no_answer"))
    client = make_client(llm)
    codes = [post(client, f"question {i}").status_code for i in range(PER_VISITOR_MINUTE + 1)]
    assert codes == [200] * PER_VISITOR_MINUTE + [429]
    assert llm.calls == PER_VISITOR_MINUTE


@pytest.mark.parametrize("question", ["", "   ", "x" * 201])
def test_bad_question_never_reaches_the_model(make_client, question):
    llm = FakeLLM(reply("no_answer"))
    client = make_client(llm)
    assert post(client, question).status_code == 422
    assert client.post("/ask", data={"question": question}).status_code == 422
    assert llm.calls == 0


# --- when it can't work ----------------------------------------------------------------------------


def test_api_failure_is_a_sentence_not_a_crash(make_client):
    client = make_client(FakeLLM(RuntimeError("secret detail")))
    response = client.post("/ask", data={"question": "How is the food?"})
    assert response.status_code == 503
    assert "not available right now" in response.text and "secret detail" not in response.text


def test_no_search_means_no_answers(data):
    client = TestClient(create_app(data, rank=False))
    assert post(client).status_code == 503
    assert client.get("/ask").status_code == 200


# --- the page --------------------------------------------------------------------------------------


def test_opening_the_page_never_calls_the_model(make_client):
    llm = FakeLLM(reply("no_answer"))
    page = make_client(llm).get("/ask?question=How is the food?")
    assert page.status_code == 200 and "Ask the reviews" in page.text
    assert llm.calls == 0


def test_page_shows_claims_links_and_cited_reviews(make_client):
    page = make_client(FakeLLM(PRICES, reply("answered", GOOD))).post("/ask", data={"question": "Prices?"}).text
    assert GOOD["text"] in page
    assert 'href="#review-2"' in page and 'id="review-2"' in page
    assert "1 complaining about price" in page
    assert '<mark class="negative-bg">غالي كتير</mark>' in page
    assert 'id="review-1"' not in page  # not cited


def test_question_and_answer_are_escaped(make_client):
    claim = {**GOOD, "text": "<script>bad()</script>"}
    page = make_client(FakeLLM(PRICES, reply("answered", claim))).post(
        "/ask", data={"question": "<script>alert(1)</script>"}).text
    assert "<script>" not in page


def test_examples_are_not_test_questions():
    dev = set(load_questions("dev")["question"])
    assert set(EXAMPLE_QUESTIONS) <= dev


# --- the live client -------------------------------------------------------------------------------


def test_live_client_leaves_the_cache_file_alone(monkeypatch, tmp_path):
    for name, value in {"LLM_BASE_URL": "https://example.invalid", "LLM_API_KEY": "k", "LLM_MODEL": "m",
                        "LLM_RPM": 12}.items():
        monkeypatch.setattr(config, name, value)
    path = tmp_path / "cache.jsonl"
    path.write_text("not json")  # reading it would fail
    monkeypatch.setattr(llm_module, "CACHE_PATH", path)
    llm = LLM(live=True)
    assert llm.min_interval == 0

    class Message:
        content = "{}"

        def model_dump(self, **kwargs):
            return {"content": "{}"}

    llm._store("key", Message(), None, 1.0, whole=True)
    assert path.read_text() == "not json"
