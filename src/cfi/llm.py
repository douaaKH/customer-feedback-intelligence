import hashlib
import json
import time

from openai import OpenAI

from cfi import config

CACHE_PATH = config.PROCESSED_DIR / "llm_cache.jsonl"


class LLM:
    """Thin client over any OpenAI-compatible chat endpoint, with throttling and a response cache.

    The cache stores raw response text keyed by everything that affects the output
    (model, messages, parameters), so re-running an experiment never re-calls the API
    and changing the prompt or model naturally produces new calls. Each entry also keeps the
    token usage and latency of the original call (absent in entries cached before they were recorded).

    `live=True` is for the app, where a visitor is waiting: nothing is read from or written to the cache
    file, calls are not spaced out (LLM_RPM), and a slow or refused call gives up sooner.
    """

    def __init__(self, model: str | None = None, live: bool = False):
        self.model = model or config.LLM_MODEL
        if not (config.LLM_BASE_URL and config.LLM_API_KEY and self.model):
            raise RuntimeError("Set LLM_BASE_URL, LLM_API_KEY and LLM_MODEL in .env")
        self.client = OpenAI(base_url=config.LLM_BASE_URL, api_key=config.LLM_API_KEY,
                             **({"max_retries": 1, "timeout": 30} if live else {"max_retries": 5}))
        self.live = live
        self.min_interval = 60 / config.LLM_RPM if config.LLM_RPM and not live else 0
        self._last_call = 0.0
        self._cache = {} if live else self._load_cache()
        self.last_meta: dict = {}  # usage and latency of the most recent request (original call if cached)

    def complete_json(self, system: str, user: str, run: int = 1, max_tokens: int | None = None) -> dict:
        """`run` > 1 gives the same request a separate cache entry, to sample it again (run-to-run noise).

        The run number is part of the cache key only; it is never sent to the API. Run 1 keeps
        the original key, so earlier results count as run 1.
        """
        request = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "response_format": {"type": "json_object"},
        }
        if config.LLM_REASONING_EFFORT:
            request["reasoning_effort"] = config.LLM_REASONING_EFFORT
        if max_tokens:  # only when set, so that existing cache keys stay valid
            request["max_tokens"] = max_tokens

        entry = self._send(request, run)
        return json.loads(entry["text"])

    def chat(self, messages: list[dict], tools: list[dict], tool_choice: str = "auto", run: int = 1,
             max_tokens: int | None = None) -> dict:
        """One turn of a conversation with tools. Returns the model's whole message, as a dict.

        It holds either `tool_calls` (the tools it asks for; running them is the caller's job) or the final
        JSON in `content`. To continue, append it unchanged to `messages`: Gemini puts a signature in each
        tool call (`extra_content`) and rejects the next turn if it is missing.
        """
        request = {
            "model": self.model,
            "messages": messages,
            "tools": tools,
            "tool_choice": tool_choice,
            "response_format": {"type": "json_object"},
        }
        if config.LLM_REASONING_EFFORT:
            request["reasoning_effort"] = config.LLM_REASONING_EFFORT
        if max_tokens:
            request["max_tokens"] = max_tokens
        return self._send(request, run)["message"]

    def _send(self, request: dict, run: int) -> dict:
        """The cache entry for a request, calling the API only if it is not cached yet."""
        keyed = request if run == 1 else {**request, "run": run}
        key = hashlib.sha256(json.dumps(keyed, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        cached = key in self._cache
        if not cached:
            self._throttle()
            start = time.perf_counter()
            response = self.client.chat.completions.create(**request)
            latency = time.perf_counter() - start
            usage = response.usage.model_dump() if response.usage else None
            self._store(key, response.choices[0].message, usage, latency, whole="tools" in request)
        entry = self._cache[key]
        self.last_meta = {"cached": cached, **usage_summary(entry.get("usage")), "latency_s": entry.get("latency_s")}
        return entry

    def _throttle(self) -> None:
        wait = self._last_call + self.min_interval - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        self._last_call = time.monotonic()

    def _load_cache(self) -> dict[str, dict]:
        if not CACHE_PATH.exists():
            return {}
        with CACHE_PATH.open(encoding="utf-8") as f:
            return {entry["key"]: entry for entry in map(json.loads, f)}

    def _store(self, key: str, message, usage: dict | None, latency: float, whole: bool) -> None:
        entry = {"key": key, "model": self.model, "text": message.content or "", "usage": usage,
                 "latency_s": round(latency, 3)}
        if whole:  # conversations with tools need more than the text (see chat)
            entry["message"] = message.model_dump(exclude_none=True)
        self._cache[key] = entry
        if self.live:
            return
        CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        with CACHE_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def usage_summary(usage: dict | None) -> dict:
    """Input, output and reasoning tokens from an OpenAI-style `usage` dict (None when not recorded).

    In the OpenAI format, reasoning tokens are part of `completion_tokens`, so output tokens already
    include them. Providers differ, so the raw `usage` dict stays in the cache for checking.
    """
    usage = usage or {}
    details = usage.get("completion_tokens_details") or {}
    return {
        "input_tokens": usage.get("prompt_tokens"),
        "output_tokens": usage.get("completion_tokens"),
        "reasoning_tokens": details.get("reasoning_tokens"),
    }
