"""The web app: connects every address (pages and /api/... data) to the functions in store.py.

Run it with:   uv run uvicorn cfi.app:app --reload
Then open:     http://localhost:8000/docs   (interactive list of every address, made by FastAPI)

This file only receives requests, checks their filters, and returns what store.py answers. All the
logic lives in store.py. It never calls the LLM: it reads the predictions file built offline. The one
outside call is the search box: the typed query is sent to the embedding model (Gemini) to search by
meaning. If that is not possible (no key, reviews not embedded, network error), the box falls back to
exact-text search, so the page always works.

Two kinds of answers:
- /api/... addresses return data (JSON), for programs and for exploring at /docs.
- Page addresses (/, ...) return finished HTML: a template from web/templates is filled in here, on the
  server, and only the result is sent. web/static (CSS) is the only folder the browser can fetch as is.
"""

import logging
from pathlib import Path
from typing import Annotated, Literal, get_args

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from openai import OpenAIError

from cfi import store, views
from cfi.search import cached_index

WEB_DIR = Path(__file__).parent / "web"
templates = Jinja2Templates(directory=WEB_DIR / "templates")  # escapes review text, so it can't inject HTML
log = logging.getLogger(__name__)

Sentiment = Literal["positive", "negative", "neutral"]
Topic = Literal["food", "price", "service", "speed", "place", "cleanliness", "variety", "other"]
Polarity = Literal["positive", "negative"]
Split = Literal["dev", "test"]

SIGNS = {"positive": "+", "negative": "-"}


def topic_tag(topic: str | None, polarity: str | None) -> str | None:
    """("price", "negative") → "price-"; a topic alone stays "price" (praise or complaint)."""
    return f"{topic}{SIGNS[polarity]}" if topic and polarity else topic


def choice(value: str | None, allowed) -> str | None:
    """A page filter: the value if allowed, else None ("all"). Forms send "" for "all", and a page
    should ignore an odd value in the address rather than show an error."""
    return value if value in get_args(allowed) else None


def create_app(data: dict | None = None, rank=None) -> FastAPI:
    """Build the app. Tests pass small fake `data`; otherwise the predictions file is read on the
    first request (not at import, so importing this module never fails).

    `rank(query) -> review ids, best first` is the search by meaning. None: the Gemini search, built
    on the first search from cached vectors. False: exact-text search only. Tests pass a fake one.
    """
    app = FastAPI(
        title="Customer Feedback Intelligence",
        description="Sentiment and topics of Lebanese Arabic reviews, with evidence quoted from each review.",
    )
    app.state.data = data
    app.state.rank = rank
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
                app.state.rank = cached_index([r["review_id"] for r in reviews], [r["text"] for r in reviews]).rank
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
