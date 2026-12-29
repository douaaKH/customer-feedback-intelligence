"""The question box of the app: system C behind limits and checks (docs/experiments.md §14 and §20).

`Asker.ask()` does, in order:

    1. refuse an empty or too long question
    2. return the saved answer if the same question was asked recently (free, so it does not use the limits)
    3. refuse if a limit is reached
    4. ask system C, with the prompt and tools that were tested
    5. remove every claim whose evidence does not match what the tools returned

Questions, answers and counters live in memory only: they are lost when the server stops.
"""

import logging
import time
from collections import OrderedDict, deque
from collections.abc import Callable
from threading import Lock
from types import SimpleNamespace

from openai import OpenAIError

from cfi.qa_run import build_prompt
from cfi.qa_tools import answer_with_tools

log = logging.getLogger(__name__)

PROMPT = "qa_v3"
MAX_QUESTION_CHARS = 200
SAVED_ANSWERS = 200

MINUTE, DAY = 60, 24 * 60 * 60  # seconds
PER_VISITOR_MINUTE, PER_VISITOR_DAY, TOTAL_DAY = 5, 20, 200


class AskError(Exception):
    """A question that gets no answer: `status` is the HTTP code, the message is shown to the visitor."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status, self.message = status, message


class Limits:
    """Counts the paid questions of the last 24 hours. TOTAL_DAY also bounds the memory used."""

    def __init__(self, clock: Callable[[], float] = time.monotonic):
        self.clock = clock
        self._asked: deque[tuple[float, str]] = deque()  # (time, visitor), oldest first
        self._lock = Lock()  # requests run in parallel threads

    def take(self, visitor: str) -> None:
        """Count one question, or raise AskError if a limit is reached (a refused one is not counted)."""
        with self._lock:
            now = self.clock()
            while self._asked and now - self._asked[0][0] >= DAY:
                self._asked.popleft()
            mine = [t for t, v in self._asked if v == visitor]
            if len(self._asked) >= TOTAL_DAY:
                raise AskError(429, "The demo has reached its number of questions for today. Please come back tomorrow.")
            if len(mine) >= PER_VISITOR_DAY:
                raise AskError(429, f"You have reached the limit of {PER_VISITOR_DAY} questions per day.")
            if sum(now - t < MINUTE for t in mine) >= PER_VISITOR_MINUTE:
                raise AskError(429, "Too many questions in a short time. Please wait a minute.")
            self._asked.append((now, visitor))


def is_supported(claim: dict, record: dict) -> bool:
    """True if the claim has evidence, C received every review it cites, and a tool returned every count.

    A number written only inside the sentence is not checked.
    """
    if not claim["review_ids"] and not claim["counts"]:
        return False
    return (set(claim["review_ids"]) <= set(record["seen_ids"])
            and all(record["tool_counts"].get(key) == n for key, n in claim["counts"].items()))


def to_answer(record: dict, business: str) -> dict:
    """What the visitor gets, from system C's record. `message` is a fixed sentence when there is no claim."""
    claims = [c for c in record["claims"] if is_supported(c, record)]
    status = record["status"]
    if status not in ("no_answer", "off_topic") and not claims:
        status = "unverified"  # broken reply, or nothing left after the checks
    message = {
        "answered": None,
        "no_answer": "I could not find this in the reviews.",
        "off_topic": f"I can only answer questions about {business}'s reviews.",
        "unverified": "I could not give a reliable answer to this question. Try asking it in another way.",
    }[status]
    return {"status": status, "message": message, "claims": claims, "removed": len(record["claims"]) - len(claims)}


class Asker:
    """`rank` is the search by meaning; `make_llm()` gives a client for one question (never shared, since
    questions run in parallel and the client remembers its last call)."""

    def __init__(self, business: str, reviews: list[dict], rank, make_llm, limits: Limits | None = None):
        self.business, self.reviews, self.make_llm = business, reviews, make_llm
        self.search = SimpleNamespace(rank=rank)
        self.prompt = build_prompt("tools", PROMPT, business)
        self.limits = limits or Limits()
        self._saved: OrderedDict[str, dict] = OrderedDict()  # shared by all visitors, oldest first
        self._lock = Lock()

    def ask(self, question: str, visitor: str) -> dict:
        question = " ".join(question.split())
        if not question:
            raise AskError(422, "Please type a question.")
        if len(question) > MAX_QUESTION_CHARS:
            raise AskError(422, f"Please keep the question under {MAX_QUESTION_CHARS} characters.")
        key = question.casefold()
        with self._lock:
            if key in self._saved:
                return self._saved[key]

        self.limits.take(visitor)  # before the call: a failed one may have cost money too
        try:
            record = answer_with_tools(question, self.reviews, self.search, self.prompt, self.make_llm())
        except (OpenAIError, RuntimeError) as e:  # network, quota, no key
            log.warning("question answering failed: %s", type(e).__name__)
            raise AskError(503, "Answers are not available right now. Please try again later.") from e

        answer = to_answer(record, self.business)
        if answer["status"] != "unverified":  # a bad answer is not kept, so asking again can work
            with self._lock:
                self._saved[key] = answer
                while len(self._saved) > SAVED_ANSWERS:
                    self._saved.popitem(last=False)
        return answer
