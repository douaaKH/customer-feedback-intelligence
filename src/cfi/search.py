"""Search systems: each one ranks review ids for a free-text query.

BM25 is the keyword baseline: it scores a review by the query words it contains, giving rare words
more weight and repeated words less. Matching is on words after light Arabic normalization (spelling
variants and the article "ال"), so it can only match a query written in the reviews' script.

EmbeddingSearch ranks every review by cosine similarity between its vector and the query's vector, from
the same embedding model, so it can match a review that shares no word with the query.

HybridSearch merges several rankings with Reciprocal Rank Fusion (ranks, not scores, since BM25 scores
and cosine similarities are on different scales).
"""

import math
import re
import sys
from collections import Counter, defaultdict

import numpy as np

from cfi import config
from cfi.embed import Embedder
from cfi.text import normalize

_WORD = re.compile(r"\w+")
# Article "ال" with attached prefixes ("و", then one of "ف ب ك"), and "لل" (ل + ال). Word stays >= 2 letters.
_ARTICLE = re.compile(r"^(?:و?[فبك]?ال|و?لل)(?=\w\w)")


def tokenize(text: str) -> list[str]:
    """Words for keyword matching: normalized, lowercased, article stripped ("الشاورما" -> "شاورما")."""
    return [_ARTICLE.sub("", w) for w in _WORD.findall(normalize(text).lower())]


class BM25:
    """Okapi BM25 over a fixed list of documents (Lucene's IDF, so scores are never negative)."""

    def __init__(self, ids: list[int], texts: list[str], k1: float = 1.2, b: float = 0.75):
        self.ids = list(ids)
        self.k1, self.b = k1, b
        self.docs = [Counter(tokenize(t)) for t in texts]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avg_length = sum(self.lengths) / len(self.docs)
        df = Counter(word for d in self.docs for word in d)
        n = len(self.docs)
        self.idf = {w: math.log(1 + (n - f + 0.5) / (f + 0.5)) for w, f in df.items()}

    def scores(self, query: str) -> list[float]:
        words = set(tokenize(query))
        out = []
        for doc, length in zip(self.docs, self.lengths):
            norm = self.k1 * (1 - self.b + self.b * length / self.avg_length)
            out.append(sum(
                self.idf[w] * doc[w] * (self.k1 + 1) / (doc[w] + norm) for w in words if w in doc
            ))
        return out

    def rank(self, query: str) -> list[int]:
        """Review ids that share at least one word with the query, best first (ties keep id order)."""
        scored = [(s, i) for s, i in zip(self.scores(query), self.ids) if s > 0]
        return [i for _, i in sorted(scored, key=lambda pair: -pair[0])]


class EmbeddingSearch:
    """Every review ranked by cosine similarity to the query (no cut-off: the threshold is separate)."""

    def __init__(self, embedder: Embedder, ids: list[int], texts: list[str]):
        self.embedder = embedder
        self.ids = np.array(list(ids))
        self.vectors = embedder.embed(list(texts))

    def scores(self, query: str) -> np.ndarray:
        return self.vectors @ self.embedder.embed([query])[0]

    def rank(self, query: str) -> list[int]:
        order = np.argsort(-self.scores(query), kind="stable")  # ties keep id order
        return self.ids[order].tolist()


RRF_K = 60  # standard constant from the RRF paper (Cormack et al., 2009); not tuned on our queries


def reciprocal_rank_fusion(rankings: list[list[int]], k: int = RRF_K) -> list[int]:
    """Ids by summed 1 / (k + rank) over the rankings; an id missing from a ranking gets nothing from it."""
    scores: dict[int, float] = defaultdict(float)
    for ranking in rankings:
        for rank, rid in enumerate(ranking, start=1):
            scores[rid] += 1 / (k + rank)
    return sorted(scores, key=lambda rid: -scores[rid])  # ties keep first-seen order


class HybridSearch:
    def __init__(self, *systems):
        self.systems = systems

    def rank(self, query: str) -> list[int]:
        return reciprocal_rank_fusion([system.rank(query) for system in self.systems])


# --- the search used by the app (chosen in docs/experiments.md §11-§12) ---------------------------

SEARCH_MODEL = "gemini"


def cached_index(ids: list[int], texts: list[str], model: str = SEARCH_MODEL,
                 save: bool = True) -> EmbeddingSearch:
    """The app's search, built only from cached review vectors, so it never makes a user wait.

    Raises if a review is not embedded yet (the app then falls back to text search) or if there is no
    API key. `python -m cfi.search index` embeds the reviews once.
    `save=False` keeps the vectors of new queries in memory only.
    """
    embedder = Embedder(model, save=save)
    missing = embedder.missing(texts)
    if missing:
        raise LookupError(f"{missing} reviews not embedded yet: run `uv run python -m cfi.search index`")
    return EmbeddingSearch(embedder, ids, texts)


def build_index(business: str = config.BUSINESS, model: str = SEARCH_MODEL) -> None:
    """Embed every review of the business (only those not cached yet)."""
    from cfi.data import load_business

    reviews = load_business(business)
    embedder = Embedder(model)
    print(f"{embedder.missing(reviews['review'].tolist())} reviews to embed with {embedder.model}")
    embedder.embed(reviews["review"].tolist())
    print(f"Done: {embedder.new_texts} embedded, cache in {embedder.cache_path}")


if __name__ == "__main__":
    if sys.argv[1:] != ["index"]:
        sys.exit("usage: python -m cfi.search index")
    build_index()
