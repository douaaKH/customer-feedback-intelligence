"""Question answering: the answer format shared by the three systems (docs/experiments.md §15).

Every system (full context, RAG, tool use) must reply with the same JSON:

    {"status": "answered",
     "claims": [{"text": "...", "review_ids": [1420, 1445], "counts": {"place-": 21}}]}

One run of a system on a split is saved as a JSON list with one record per question. A record holds the
parsed answer plus what the model was given, so that a wrong answer can be traced:

    qa_id, status, claims, problems, raw
    seen_ids      reviews the model received (all of them, the 10 retrieved, or what its tools returned)
    tool_counts   counts its tools returned ("place-" -> 21), or None for systems without a counts tool
    tool_calls    names and arguments, in order (tool use only)
    latency_s, input_tokens, output_tokens
"""

from collections.abc import Iterable
from pathlib import Path

from cfi import config
from cfi.extract import unwrap
from cfi.labeling import SENTIMENTS, TOPICS, _slug

SYSTEMS = ["full", "rag", "tools"]  # A, B and C in docs/experiments.md §15
STATUSES = ["answered", "no_answer", "off_topic"]
MAX_CLAIMS = 5
MAX_REVIEW_IDS = 5  # per claim: examples to check, not the full list

# Cost limit per reply (§14). Five short claims need a few hundred tokens; the rest leaves room for thinking.
MAX_OUTPUT_TOKENS = 2000
TOP_K = 10  # reviews returned by one search, the cut-off used to evaluate search (§10)

# What a claim may count: all reviews, a sentiment, a topic with its polarity, or a topic either way.
COUNT_KEYS = {"total", *SENTIMENTS, *TOPICS, *(f"{t}{sign}" for t in TOPICS for sign in "+-")}


def count_reviews(labels: Iterable[tuple[str, Iterable[str]]]) -> dict[str, int]:
    """Number of reviews per count key, from one (sentiment, tags) pair per review.

    Used on gold labels to check answers. A review counts once per key, so "price" can be lower than
    "price+" and "price-" added together.
    """
    counts = dict.fromkeys(COUNT_KEYS, 0)
    for sentiment, tags in labels:
        tags = set(tags)
        for key in {"total", sentiment} | tags | {tag[:-1] for tag in tags}:
            if key in counts:
                counts[key] += 1
    return counts


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _parse_review_ids(value, where: str, problems: list[str]) -> list[int]:
    if value is None:
        return []
    if not isinstance(value, list):
        problems.append(f"{where}: review_ids is not a list")
        return []
    ids = []
    for item in value:
        if isinstance(item, str) and item.strip().isdecimal():
            problems.append(f"{where}: review id {item!r} is text")  # usable, but still recorded
            item = int(item)
        if not _is_int(item):
            problems.append(f"{where}: invalid review id {item!r}")
        elif item not in ids:
            ids.append(item)
    if len(ids) > MAX_REVIEW_IDS:
        problems.append(f"{where}: {len(ids)} review ids, more than {MAX_REVIEW_IDS}")
    return ids[:MAX_REVIEW_IDS]


def _parse_counts(value, where: str, problems: list[str]) -> dict[str, int]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        problems.append(f"{where}: counts is not an object")
        return {}
    counts = {}
    for key, number in value.items():
        if key in COUNT_KEYS and _is_int(number):
            counts[key] = number
        else:
            problems.append(f"{where}: invalid count {key!r}: {number!r}")
    return counts


def parse_answer(output) -> dict:
    """Validate the model's JSON. Invalid parts are dropped and recorded in `problems`, never raised.

    A claim with no evidence at all is kept and recorded: dropping it would hide the failure from grading.
    Whether a cited id was really given to the model is checked later (cfi.qa_eval), not here.
    """
    output, problems = unwrap(output)
    if not isinstance(output, dict):
        return {"status": "", "claims": [], "problems": [*problems, "output is not a JSON object"]}

    status = output.get("status")
    if status not in STATUSES:
        problems.append(f"invalid status {status!r}")
        status = ""

    raw_claims = output.get("claims") or []
    if not isinstance(raw_claims, list):
        problems.append("claims is not a list")
        raw_claims = []

    claims = []
    for i, claim in enumerate(raw_claims, 1):
        where = f"claim {i}"
        text = claim.get("text") if isinstance(claim, dict) else None
        if not isinstance(text, str) or not text.strip():
            problems.append(f"{where}: no text")
            continue
        review_ids = _parse_review_ids(claim.get("review_ids"), where, problems)
        counts = _parse_counts(claim.get("counts"), where, problems)
        if not review_ids and not counts:
            problems.append(f"{where}: no review_ids and no counts")
        claims.append({"text": text.strip(), "review_ids": review_ids, "counts": counts})

    if len(claims) > MAX_CLAIMS:
        problems.append(f"{len(claims)} claims, more than {MAX_CLAIMS}")
        claims = claims[:MAX_CLAIMS]
    if status == "answered" and not claims:
        problems.append("answered without claims")
    if status in ("no_answer", "off_topic") and claims:
        problems.append(f"{status} with claims")
        claims = []  # a refusal shows a fixed sentence, so these would never be displayed
    return {"status": status, "claims": claims, "problems": problems}


def run_name(system: str, prompt: str, model: str, split: str, run: int = 1) -> str:
    model_slug = model.replace("/", "_").replace(":", "_")
    suffix = "" if run == 1 else f"_run{run}"
    return f"{_slug(config.BUSINESS)}_qa_{split}_{system}_{prompt}_{model_slug}{suffix}"


def run_path(system: str, prompt: str, model: str, split: str, run: int = 1) -> Path:
    return config.PROCESSED_DIR / f"{run_name(system, prompt, model, split, run)}.json"
