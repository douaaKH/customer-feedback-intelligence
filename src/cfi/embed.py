"""Embedding models for search, called through the OpenAI-compatible `embeddings` endpoint.

Texts are sent raw (no normalization), in batches. Vectors are scaled to length 1, so cosine similarity
is a plain dot product, and cached per model by text: a text is sent to a model at most once, and
reruns give identical vectors. The cache holds no text, only a hash of it.
"""

import hashlib
import time

import numpy as np
from openai import OpenAI

from cfi import config

BATCH_SIZE = 100

# name -> (base_url, api_key, model). Ollama ignores the key but the client requires one.
MODELS = {
    "gemini": lambda: (config.GEMINI_BASE_URL, config.GEMINI_API_KEY, config.GEMINI_EMBED_MODEL),
    "bge-m3": lambda: (config.OLLAMA_BASE_URL, "ollama", "bge-m3"),
}
# Texts per minute allowed (None = no limit). Gemini's free tier counts each text in a batch as one
# request, limit 100 per minute, so batching saves round trips but not quota.
TEXTS_PER_MINUTE = {"gemini": 80, "bge-m3": None}


def text_key(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def unit(vectors: np.ndarray) -> np.ndarray:
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


class Embedder:
    def __init__(self, name: str, client=None, cache_dir=config.PROCESSED_DIR, save: bool = True):
        """`save=False`: new vectors stay in memory, the cache file is only read (the app)."""
        self.save = save
        base_url, api_key, self.model = MODELS[name]()
        self.texts_per_minute = TEXTS_PER_MINUTE.get(name)
        self.batch_size = min(BATCH_SIZE, self.texts_per_minute // 2) if self.texts_per_minute else BATCH_SIZE
        if client is None:
            if not api_key:
                raise RuntimeError(f"No API key for embedding model {name!r}: set LLM_API_KEY or GEMINI_API_KEY")
            client = OpenAI(base_url=base_url, api_key=api_key, max_retries=5)
        self.client = client
        self.cache_path = cache_dir / f"embeddings_{self.model.replace('/', '_').replace(':', '_')}.npz"
        self._cache = self._load_cache()
        self.new_texts = 0  # texts sent to the model by this instance (0 when all were cached)
        self._next_call = 0.0  # monotonic time before which the next batch must wait (rate limit)

    def missing(self, texts: list[str]) -> int:
        """How many distinct texts are not cached yet (embedding them would call the model)."""
        return len({text_key(t) for t in texts} - self._cache.keys())

    def embed(self, texts: list[str]) -> np.ndarray:
        """Unit vectors, one row per text, in input order. Only uncached texts are sent."""
        missing = list(dict.fromkeys(t for t in texts if text_key(t) not in self._cache))
        for start in range(0, len(missing), self.batch_size):
            batch = missing[start:start + self.batch_size]
            self._throttle(len(batch))
            response = self.client.embeddings.create(model=self.model, input=batch)
            rows = response.data
            if len(rows) != len(batch):
                raise RuntimeError(f"{self.model}: sent {len(batch)} texts, got {len(rows)} vectors")
            if all(r.index is not None for r in rows):  # Gemini leaves index empty: keep the reply order
                rows = sorted(rows, key=lambda r: r.index)
            vectors = unit(np.array([r.embedding for r in rows], dtype=np.float32))
            self._cache.update({text_key(t): v for t, v in zip(batch, vectors)})
            self.new_texts += len(batch)
            self._save_cache()  # after every batch, so a failure keeps what was already embedded
        return np.stack([self._cache[text_key(t)] for t in texts])

    def _throttle(self, n_texts: int) -> None:
        """Spread batches so at most `texts_per_minute` texts are sent per minute, across embed() calls."""
        if not self.texts_per_minute:
            return
        wait = self._next_call - time.monotonic()
        if wait >= 1:
            print(f"  waiting {wait:.0f}s (rate limit: {self.texts_per_minute} texts per minute)")
        if wait > 0:
            time.sleep(wait)
        self._next_call = time.monotonic() + 60 * n_texts / self.texts_per_minute

    def _load_cache(self) -> dict[str, np.ndarray]:
        if not self.cache_path.exists():
            return {}
        data = np.load(self.cache_path)
        return dict(zip(data["keys"].tolist(), data["vectors"]))

    def _save_cache(self) -> None:
        if not self.save:
            return
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        keys = list(self._cache)
        np.savez(self.cache_path, keys=np.array(keys), vectors=np.stack([self._cache[k] for k in keys]))
