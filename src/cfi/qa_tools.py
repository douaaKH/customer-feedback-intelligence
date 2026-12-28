"""System C: the model asks for tools, our code runs them (docs/experiments.md §15).

The model starts with no reviews. Each turn it either asks for tools or gives its final answer; code runs
the tools, sends the results back and logs them. Counts come from the stored predictions, never from the
model. The tools only read, so the worst a prompt injection can do is one wrong answer (§14).
"""

import json
import time

from cfi import store
from cfi.labeling import SENTIMENTS, TOPICS
from cfi.qa import MAX_OUTPUT_TOKENS, TOP_K, count_reviews, parse_answer

MAX_TOOL_CALLS = 5  # per question
MAX_TAG_REVIEWS = 20  # review texts per reviews_by_tag call; the count it returns is always the full one
RETRY_MESSAGE = "Your last reply was not valid JSON. Reply again with only the JSON object."

# "price+", "price-" and "price" (either). A list, not a set: a stable order keeps the LLM cache valid.
TAGS = [f"{topic}{sign}" for topic in TOPICS for sign in ("+", "-", "")]
SUMMARY_KEYS = ["total", *SENTIMENTS, *TAGS]


def _tool(name: str, description: str, **properties) -> dict:
    parameters = {"type": "object", "properties": properties, "required": list(properties)}
    return {"type": "function", "function": {"name": name, "description": description, "parameters": parameters}}


# Kept short: the prompt (qa_v1_tools.md) says when to use each one.
TOOL_SCHEMAS = [
    _tool("summary", "Number of reviews in total, by overall sentiment and by topic. No review text."),
    _tool("reviews_by_tag", f"Exact number of reviews with a tag, and the text of up to {MAX_TAG_REVIEWS} of them.",
          tag={"type": "string", "enum": TAGS}),
    _tool("search", f"The {TOP_K} reviews closest in meaning to a query.", query={"type": "string"}),
]


class Tools:
    """The three tools over the stored predictions, with a log of what one question received."""

    def __init__(self, reviews: list[dict], search):
        self.reviews, self.search_index = reviews, search
        self.calls: list[dict] = []  # name, arguments, and the ids or the error returned
        self.counts: dict[str, int] = {}
        self.seen_ids: list[int] = []

    def run(self, name: str, arguments: str) -> dict:
        """Run one requested call. A bad request returns an error the model can read and correct."""
        if len(self.calls) >= MAX_TOOL_CALLS:
            return {"error": f"limit of {MAX_TOOL_CALLS} tool calls reached: answer with what you have"}
        try:
            args = json.loads(arguments or "{}")
        except json.JSONDecodeError:
            args = None
        if not isinstance(args, dict):
            args, result = arguments, {"error": "arguments are not a JSON object"}
        elif name == "summary":
            result = self._summary()
        elif name == "reviews_by_tag":
            result = self._reviews_by_tag(args.get("tag"))
        elif name == "search":
            result = self._search(args.get("query"))
        else:
            result = {"error": f"unknown tool {name!r}"}
        ids = [r["review_id"] for r in result.get("reviews", [])]
        self.seen_ids += [i for i in ids if i not in self.seen_ids]
        error = {"error": result["error"]} if "error" in result else {}
        self.calls.append({"name": name, "arguments": args, "review_ids": ids, **error})
        return result

    def _summary(self) -> dict:
        counts = count_reviews((r["prediction"]["sentiment"], r["prediction"]["topics"]) for r in self.reviews)
        counts = {key: counts[key] for key in SUMMARY_KEYS}
        self.counts.update(counts)
        return counts

    def _reviews_by_tag(self, tag) -> dict:
        if tag not in TAGS:
            return {"error": f"unknown tag {tag!r}, use one of: {', '.join(TAGS)}"}
        matches = store.filter_reviews(self.reviews, topic=tag)
        self.counts[tag] = len(matches)
        return {"tag": tag, "count": len(matches), "reviews": _texts(matches[:MAX_TAG_REVIEWS])}

    def _search(self, query) -> dict:
        if not isinstance(query, str) or not query.strip():
            return {"error": "query is empty"}
        return {"reviews": _texts(store.search(self.reviews, query, self.search_index.rank, limit=TOP_K))}


def _texts(reviews: list[dict]) -> list[dict]:
    """Only the id and the text: no gold label, split or star rating reaches the model."""
    return [{"review_id": r["review_id"], "text": r["text"]} for r in reviews]


def _total(metas: list[dict], key: str):
    values = [m.get(key) for m in metas]
    return None if None in values else round(sum(values), 3)


def _parse_reply(message: dict) -> tuple[object, dict, str]:
    """The raw reply, the parsed answer, and the error if the reply is not valid JSON ("" if it is)."""
    raw = message.get("content") or ""
    try:
        raw = json.loads(raw)
    except json.JSONDecodeError as e:
        error = f"invalid JSON: {e}"
        return raw, {"status": "", "claims": [], "problems": [error]}, error
    return raw, parse_answer(raw), ""


def answer_with_tools(question: str, reviews: list[dict], search, prompt: str, llm, run: int = 1) -> dict:
    """Ask one question, running the tools the model requests. Returns the record described in cfi.qa.

    A final reply that is not valid JSON is asked for once more. The first error stays in `problems`, so
    the format check still counts it. Time and tokens are added up over all the calls. API errors are not
    caught, as in cfi.qa_run.
    """
    tools = Tools(reviews, search)
    messages = [{"role": "system", "content": prompt}, {"role": "user", "content": f"Question: {question}"}]
    metas, tools_s = [], 0.0
    while True:
        may_call = len(tools.calls) < MAX_TOOL_CALLS
        message = llm.chat(messages, TOOL_SCHEMAS, "auto" if may_call else "none", run=run,
                           max_tokens=MAX_OUTPUT_TOKENS)
        metas.append(llm.last_meta)
        requested = message.get("tool_calls")
        if not requested or not may_call:
            break
        messages.append(message)  # whole message: Gemini needs its hidden signatures back unchanged
        start = time.perf_counter()
        for call in requested:
            result = tools.run(call["function"]["name"], call["function"]["arguments"])
            messages.append({"role": "tool", "tool_call_id": call["id"],
                             "content": json.dumps(result, ensure_ascii=False)})
        tools_s += time.perf_counter() - start

    raw, answer, error = _parse_reply(message)
    if error:
        # The extra message also makes it a new request: the same one would return the same cached reply.
        messages.append({"role": "user", "content": RETRY_MESSAGE})
        message = llm.chat(messages, TOOL_SCHEMAS, "none", run=run, max_tokens=MAX_OUTPUT_TOKENS)
        metas.append(llm.last_meta)
        raw, answer, _ = _parse_reply(message)
        answer["problems"] = [f"retried after {error}", *answer["problems"]]
    latency = _total(metas, "latency_s")
    return {
        **answer,
        "raw": raw,
        "seen_ids": tools.seen_ids,
        "tool_counts": tools.counts,
        "tool_calls": tools.calls,
        "latency_s": None if latency is None else round(latency + tools_s, 3),
        "input_tokens": _total(metas, "input_tokens"),
        "output_tokens": _total(metas, "output_tokens"),
    }
