"""The LLM client's cache, with a fake API client: no network, no key, no real cache file."""

import json
from types import SimpleNamespace

import pytest
from openai.types.chat import ChatCompletion

from cfi import config
from cfi import llm as llm_module
from cfi.llm import LLM, usage_summary


class FakeUsage:
    def model_dump(self):
        return {"prompt_tokens": 100, "completion_tokens": 20,
                "completion_tokens_details": {"reasoning_tokens": 5}}


class FakeClient:
    def __init__(self):
        self.requests = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **request):
        self.requests.append(request)
        content = json.dumps({"answer": len(self.requests)})
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))], usage=FakeUsage()
        )


@pytest.fixture
def settings(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "LLM_BASE_URL", "https://example.invalid/v1")
    monkeypatch.setattr(config, "LLM_API_KEY", "test-key")
    monkeypatch.setattr(config, "LLM_MODEL", "test-model")
    monkeypatch.setattr(config, "LLM_RPM", 0)
    monkeypatch.setattr(config, "LLM_REASONING_EFFORT", None)
    monkeypatch.setattr(llm_module, "CACHE_PATH", tmp_path / "llm_cache.jsonl")


def make_llm():
    llm = LLM()
    llm.client = FakeClient()
    return llm


def test_same_request_is_answered_from_the_cache(settings):
    llm = make_llm()
    assert llm.complete_json("system", "review") == {"answer": 1}
    assert llm.last_meta["cached"] is False
    assert llm.complete_json("system", "review") == {"answer": 1}
    assert llm.last_meta["cached"] is True
    assert len(llm.client.requests) == 1
    # usage of the original call is kept for the cached answer
    assert llm.last_meta["input_tokens"] == 100 and llm.last_meta["reasoning_tokens"] == 5


def test_other_text_or_run_number_calls_again(settings):
    llm = make_llm()
    llm.complete_json("system", "review")
    llm.complete_json("system", "another review")
    llm.complete_json("system", "review", run=2)
    assert len(llm.client.requests) == 3
    assert all("run" not in r for r in llm.client.requests)  # the run number is never sent


def test_max_tokens_is_sent_only_when_set(settings):
    llm = make_llm()
    llm.complete_json("system", "review")
    llm.complete_json("system", "review", max_tokens=50)
    assert "max_tokens" not in llm.client.requests[0]  # keeps the cache keys of earlier experiments
    assert llm.client.requests[1]["max_tokens"] == 50


def test_chat_keeps_the_whole_message_including_gemini_signatures(settings):
    """Real openai types: `extra_content` is not in the OpenAI format, and Gemini rejects a turn without it."""
    reply = {"role": "assistant", "content": None, "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": "summary", "arguments": "{}"},
         "extra_content": {"google": {"thought_signature": "abc"}}}]}
    completion = ChatCompletion.model_validate({
        "id": "x", "object": "chat.completion", "created": 0, "model": "m",
        "choices": [{"index": 0, "finish_reason": "tool_calls", "message": reply}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12}})
    llm = make_llm()
    llm.client.chat.completions.create = lambda **request: completion
    messages = [{"role": "user", "content": "Question"}]
    first = llm.chat(messages, tools=[])
    assert first["tool_calls"][0]["extra_content"] == {"google": {"thought_signature": "abc"}}
    again = make_llm()  # reads it back from the cache file
    assert again.chat(messages, tools=[]) == first
    assert again.last_meta["cached"] and again.last_meta["input_tokens"] == 10
    assert again.client.requests == []


def test_cache_survives_a_new_client(settings):
    make_llm().complete_json("system", "review")
    again = make_llm()  # reads the cache file written by the first one
    assert again.complete_json("system", "review") == {"answer": 1}
    assert again.client.requests == []


def test_missing_settings_raise(settings, monkeypatch):
    monkeypatch.setattr(config, "LLM_API_KEY", None)
    with pytest.raises(RuntimeError):
        LLM()


def test_usage_summary_without_usage():
    assert usage_summary(None) == {"input_tokens": None, "output_tokens": None, "reasoning_tokens": None}
