"""The web app: connects every address (pages and /api/... data) to the functions in store.py.

Run it with:   uv run uvicorn cfi.app:app --reload
Then open:     http://localhost:8000/docs   (interactive list of every address, made by FastAPI)

This file only receives requests, checks their filters, and returns what store.py answers. All the
logic lives in store.py and ask.py. Sentiment and topics come from the predictions file built offline.
Two features call an outside model:
- The search box sends the typed query to the embedding model (Gemini) to search by meaning. If that is
  not possible (no key, reviews not embedded, network error), it falls back to exact-text search.
- The question box (/ask) sends the question to the LLM. Each new question costs money, so ask.py limits
  them, and it only answers POST: links and crawlers send GET, which must never cost anything.

Two kinds of answers:
- /api/... addresses return data (JSON), for programs and for exploring at /docs.
- Page addresses (/, ...) return finished HTML: a template from web/templates is filled in here, on the
  server, and only the result is sent. web/static (CSS) is the only folder the browser can fetch as is.
"""

import logging
from pathlib import Path
from typing import Annotated, Literal, get_args

from fastapi import FastAPI, Form, HTTPException, Query, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from openai import OpenAIError
from pydantic import BaseModel

from cfi import store, views
from cfi.ask import MAX_QUESTION_CHARS, Asker, AskError
from cfi.llm import LLM
from cfi.search import cached_index

WEB_DIR = Path(__file__).parent / "web"
templates = Jinja2Templates(directory=WEB_DIR / "templates")  # escapes review text, so it can't inject HTML


def css_version() -> int:
    """When style.css last changed. It is part of the file's address, so browsers download a new version
    instead of reusing an old saved copy."""
    return int((WEB_DIR / "static" / "style.css").stat().st_mtime)


templates.env.globals["css_version"] = css_version
log = logging.getLogger(__name__)

Sentiment = Literal["positive", "negative", "neutral"]
Topic = Literal["food", "price", "service", "speed", "place", "cleanliness", "variety", "other"]
Polarity = Literal["positive", "negative"]
Split = Literal["dev", "test"]

SIGNS = {"positive": "+", "negative": "-"}

# Shown on the ask page. From the dev questions, so the test questions stay out of the app.
EXAMPLE_QUESTIONS = ["What do customers complain about most?", "How is the shawarma?", "في تنوع بالأكل؟"]


class Question(BaseModel):
    question: str


def topic_tag(topic: str | None, polarity: str | None) -> str | None:
    """("price", "negative") → "price-"; a topic alone stays "price" (praise or complaint)."""
    return f"{topic}{SIGNS[polarity]}" if topic and polarity else topic


def choice(value: str | None, allowed) -> str | None:
    """A page filter: the value if allowed, else None ("all"). Forms send "" for "all", and a page
    should ignore an odd value in the address rather than show an error."""
    return value if value in get_args(allowed) else None


def create_app(data: dict | None = None, rank=None, make_llm=None, limits=None) -> FastAPI:
    """Build the app. Tests pass small fake `data`; otherwise the predictions file is read on the
    first request (not at import, so importing this module never fails).

    `rank(query) -> review ids, best first` is the search by meaning. None: the Gemini search, built
    on the first search from cached vectors. False: exact-text search only. Tests pass a fake one.
    `make_llm()` gives the LLM client for one question, `limits` counts the questions; tests pass their own.
    """
    app = FastAPI(
        title="Customer Feedback Intelligence",
        description="Sentiment and topics of Lebanese Arabic reviews, with evidence quoted from each review.",
    )
    app.state.data = data
    app.state.rank = rank
    app.state.asker = None
    app.mount("/static", StaticFiles(directory=WEB_DIR / "static"), name="static")

    def get_data() -> dict:
        if app.state.data is None:
            try:
                app.state.data = store.load()
            except FileNotFoundError as e:
                raise HTTPException(status_code=503, detail=str(e)) from e
        return app.state.data

    def get_rank():
        """The search by meaning, or False when it can't be built (then text search is used)."""
        if app.state.rank is None:
            reviews = get_data()["reviews"]
            try:
                app.state.rank = cached_index([r["review_id"] for r in reviews], [r["text"] for r in reviews],
                                              save=False).rank
            except (RuntimeError, LookupError, OSError) as e:  # no API key, reviews not embedded, bad cache
                log.warning("search by meaning unavailable, using text search: %s", e)
                app.state.rank = False
        return app.state.rank

    def find(reviews: list[dict], q: str | None, **filters) -> tuple[list[dict], str | None]:
        """Reviews for the filters and search box, and which search ran: "meaning", "text" or None."""
        if not q:
            return store.filter_reviews(reviews, **filters), None
        rank = get_rank()
        if rank:
            try:
                return store.search(reviews, q, rank, **filters), "meaning"
            except (OpenAIError, RuntimeError) as e:  # network, quota, bad reply: never break the page
                log.warning("search by meaning failed, using text search: %s", e)
        return store.filter_reviews(reviews, q=q, **filters), "text"

    def ask(question: str, request: Request) -> dict:
        """System C's checked answer, or AskError. A visitor is an IP address: behind a proxy (most hosts),
        uvicorn must be told to trust it (--forwarded-allow-ips), or everyone would count as one visitor."""
        if app.state.asker is None:
            rank = get_rank()
            if not rank:  # C needs its search tool
                raise AskError(503, "Answers are not available right now. Please try again later.")
            data = get_data()
            app.state.asker = Asker(data["business"], data["reviews"], rank,
                                    make_llm or (lambda: LLM(live=True)), limits)
        return app.state.asker.ask(question, request.client.host if request.client else "unknown")

    @app.get("/api/summary")
    def summary(split: Split | None = None) -> dict:
        """Overview: sentiment split and, per topic, how many reviews praise it or complain about it."""
        data = get_data()
        reviews = store.filter_reviews(data["reviews"], split=split)
        return {"business": data["business"], "model": data["model"], **store.summary(reviews)}

    @app.get("/api/reviews")
    def reviews(
        sentiment: Sentiment | None = None,
        topic: Topic | None = None,
        polarity: Annotated[Polarity | None, Query(description="with a topic: only praise or only complaints")] = None,
        split: Split | None = None,
        q: Annotated[str | None, Query(description="search by meaning, any language: the 10 best matches, "
                                                   "best first (exact text if unavailable)")] = None,
    ) -> dict:
        """Reviews matching every filter given (model output only, no gold labels). `search` says which
        search ran for `q`: "meaning", "text" (fallback) or null (no search)."""
        if polarity and not topic:
            raise HTTPException(status_code=422, detail="polarity needs a topic")
        found, search = find(get_data()["reviews"], (q or "").strip() or None, sentiment=sentiment,
                             topic=topic_tag(topic, polarity), split=split)
        return {"count": len(found), "search": search, "reviews": [store.public(r) for r in found]}

    @app.get("/api/reviews/{review_id}")
    def review(review_id: int) -> dict:
        """One review (model output only)."""
        found = store.get_review(get_data()["reviews"], review_id)
        if found is None:
            raise HTTPException(status_code=404, detail=f"review {review_id} not found")
        return store.public(found)

    @app.get("/api/quality")
    def quality() -> dict:
        """Model quality: scores on dev and test, and every review where the model and the gold labels
        differ. The only address that returns gold labels."""
        return store.quality(get_data())

    @app.post("/api/ask")
    def ask_question(body: Question, request: Request) -> dict:
        """Answer a question from the reviews. `status`: answered, no_answer, off_topic or unverified (no
        reliable answer). Each claim cites review ids, counts, or both; `removed` is the number of claims
        dropped because their evidence was wrong. 429 when a limit is reached."""
        try:
            return ask(body.question, request)
        except AskError as e:
            raise HTTPException(status_code=e.status, detail=e.message) from e

    # --- pages (HTML) --------------------------------------------------------------------------

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def overview_page(request: Request):
        data = get_data()
        summary = store.summary(data["reviews"])
        total = summary["total"]
        return templates.TemplateResponse(request, "overview.html", {
            "data": data,
            "summary": summary,
            "percent": {s: views.percent(n, total) for s, n in summary["sentiment"].items()},
            "chart": views.chart_rows(summary["topics"]),
            "complaints": store.top_quotes(data["reviews"], "negative"),
        })

    @app.get("/reviews", response_class=HTMLResponse, include_in_schema=False)
    def reviews_page(
        request: Request,
        sentiment: str | None = None,
        topic: str | None = None,
        polarity: str | None = None,
        split: str | None = None,
        q: str | None = None,
    ):
        data = get_data()
        filters = {
            "sentiment": choice(sentiment, Sentiment),
            "topic": choice(topic, Topic),
            "split": choice(split, Split),
            "q": (q or "").strip() or None,
        }
        filters["polarity"] = choice(polarity, Polarity) if filters["topic"] else None
        found, search = find(
            data["reviews"], filters["q"], sentiment=filters["sentiment"], split=filters["split"],
            topic=topic_tag(filters["topic"], filters["polarity"]),
        )
        items = [{"review": store.public(r), "pieces": views.segments(r["text"], r["prediction"]["aspects"])}
                 for r in found]
        return templates.TemplateResponse(request, "reviews.html", {
            "data": data,
            "filters": filters,
            "search": search,
            "items": items,
            "options": {"sentiment": get_args(Sentiment), "topic": get_args(Topic),
                        "polarity": get_args(Polarity), "split": get_args(Split)},
        })

    def render_ask(request: Request, question: str = "", answer: dict | None = None, error: AskError | None = None):
        data = get_data()
        cited = dict.fromkeys(i for c in answer["claims"] for i in c["review_ids"]) if answer else {}
        found = [store.get_review(data["reviews"], i) for i in cited]
        return templates.TemplateResponse(request, "ask.html", {
            "data": data,
            "question": question,
            "examples": EXAMPLE_QUESTIONS,
            "max_chars": MAX_QUESTION_CHARS,
            "error": error.message if error else None,
            "answer": answer,
            "claims": [{**c, "counts": views.count_links(c["counts"])} for c in answer["claims"]] if answer else [],
            "items": [{"review": store.public(r), "pieces": views.segments(r["text"], r["prediction"]["aspects"])}
                      for r in found],
        }, status_code=error.status if error else 200)

    @app.get("/ask", response_class=HTMLResponse, include_in_schema=False)
    def ask_page(request: Request):
        """The empty form. It never calls the LLM, whatever is in the address."""
        return render_ask(request)

    @app.post("/ask", response_class=HTMLResponse, include_in_schema=False)
    def ask_page_answer(request: Request, question: Annotated[str, Form()] = ""):
        try:
            return render_ask(request, question, answer=ask(question, request))
        except AskError as e:
            return render_ask(request, question, error=e)

    @app.get("/quality", response_class=HTMLResponse, include_in_schema=False)
    def quality_page(request: Request, split: str | None = None):
        """The only page that shows gold labels: scores, and where the model and the labels differ."""
        data = get_data()
        quality = store.quality(data)
        split = choice(split, Split)
        rows = [d for d in quality["disagreements"] if split is None or d["split"] == split]
        items = []
        for d in rows:
            review = store.get_review(data["reviews"], d["review_id"])
            items.append({
                **d,
                "pieces": views.segments(review["text"], review["prediction"]["aspects"]),
                "tags": views.tag_diff(d["prediction"]["topics"], d["gold"]["topics"]),
            })
        return templates.TemplateResponse(request, "quality.html", {
            "data": data,
            "metrics": quality["metrics"],
            "split": split,
            "total_disagreements": len(quality["disagreements"]),
            "items": items,
        })

    return app


app = create_app()
