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
    """

    def __init__(self, model: str | None = None):
        self.model = model or config.LLM_MODEL
        if not (config.LLM_BASE_URL and config.LLM_API_KEY and self.model):
            raise RuntimeError("Set LLM_BASE_URL, LLM_API_KEY and LLM_MODEL in .env")
        self.client = OpenAI(base_url=config.LLM_BASE_URL, api_key=config.LLM_API_KEY, max_retries=5)
        self.min_interval = 60 / config.LLM_RPM if config.LLM_RPM else 0
        self._last_call = 0.0
        self._cache = self._load_cache()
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

        keyed = request if run == 1 else {**request, "run": run}
        key = hashlib.sha256(json.dumps(keyed, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        cached = key in self._cache
        if not cached:
            self._throttle()
            start = time.perf_counter()
            response = self.client.chat.completions.create(**request)
            latency = time.perf_counter() - start
            usage = response.usage.model_dump() if response.usage else None
            self._store(key, response.choices[0].message.content or "", usage, latency)
        entry = self._cache[key]
        self.last_meta = {"cached": cached, **usage_summary(entry.get("usage")), "latency_s": entry.get("latency_s")}
        return json.loads(entry["text"])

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

    def _store(self, key: str, text: str, usage: dict | None, latency: float) -> None:
        entry = {"key": key, "model": self.model, "text": text, "usage": usage, "latency_s": round(latency, 3)}
        self._cache[key] = entry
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
