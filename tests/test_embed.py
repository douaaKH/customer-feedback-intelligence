from types import SimpleNamespace

import numpy as np
import pytest

from cfi import embed
from cfi.embed import Embedder
from cfi.search import EmbeddingSearch

# Hand-made 2-d "meanings": food along x, service along y.
VECTORS = {
    "الاكل طيب": [3.0, 0.0],
    "خدمة سيئة": [0.0, 2.0],
    "اكل طيب بس الخدمة بطيئة": [1.0, 1.0],
    "akel tayeb": [1.0, 0.1],
}


class FakeClient:
    def __init__(self):
        self.calls = []
        self.embeddings = SimpleNamespace(create=self.create)

    def create(self, model, input):
        self.calls.append(list(input))
        data = [SimpleNamespace(index=i, embedding=VECTORS[t]) for i, t in enumerate(input)]
        return SimpleNamespace(data=list(reversed(data)))  # order restored from `index`


@pytest.fixture
def client():
    return FakeClient()


def test_embed_returns_unit_vectors_in_input_order(client, tmp_path):
    vectors = Embedder("bge-m3", client=client, cache_dir=tmp_path).embed(["خدمة سيئة", "الاكل طيب"])
    assert np.allclose(vectors, [[0, 1], [1, 0]])


def test_embed_keeps_reply_order_when_index_is_missing(client, tmp_path):
    client.create = lambda model, input: SimpleNamespace(
        data=[SimpleNamespace(index=None, embedding=VECTORS[t]) for t in input])
    client.embeddings = SimpleNamespace(create=client.create)
    vectors = Embedder("bge-m3", client=client, cache_dir=tmp_path).embed(["خدمة سيئة", "الاكل طيب"])
    assert np.allclose(vectors, [[0, 1], [1, 0]])


def test_embed_sends_each_text_once_and_caches_to_disk(client, tmp_path):
    embedder = Embedder("bge-m3", client=client, cache_dir=tmp_path)
    embedder.embed(["الاكل طيب", "الاكل طيب", "خدمة سيئة"])
    embedder.embed(["خدمة سيئة"])
    assert client.calls == [["الاكل طيب", "خدمة سيئة"]]
    assert embedder.new_texts == 2

    again = Embedder("bge-m3", client=client, cache_dir=tmp_path)
    again.embed(["الاكل طيب"])
    assert again.new_texts == 0 and len(client.calls) == 1


def test_embed_batches(client, tmp_path, monkeypatch):
    monkeypatch.setattr(embed, "BATCH_SIZE", 2)
    Embedder("bge-m3", client=client, cache_dir=tmp_path).embed(list(VECTORS)[:3])
    assert [len(c) for c in client.calls] == [2, 1]


def test_embedding_search_ranks_all_reviews_by_cosine(client, tmp_path):
    texts = ["الاكل طيب", "خدمة سيئة", "اكل طيب بس الخدمة بطيئة"]
    search = EmbeddingSearch(Embedder("bge-m3", client=client, cache_dir=tmp_path), [10, 20, 30], texts)
    assert search.rank("akel tayeb") == [10, 30, 20]  # no shared word, still found; nothing dropped
    assert search.scores("الاكل طيب")[0] == pytest.approx(1.0)


def test_rate_limit_spreads_batches_across_calls(client, tmp_path, monkeypatch):
    clock, sleeps = [0.0], []
    monkeypatch.setattr(embed.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(embed.time, "sleep", lambda s: (sleeps.append(s), clock.__setitem__(0, clock[0] + s)))
    monkeypatch.setitem(embed.TEXTS_PER_MINUTE, "bge-m3", 4)  # batches of 2, 2 texts = 30 s of quota
    embedder = Embedder("bge-m3", client=client, cache_dir=tmp_path)
    embedder.embed(list(VECTORS)[:3])  # batches of 2 then 1
    embedder.embed(["akel tayeb"])  # a separate call still waits
    assert [len(c) for c in client.calls] == [2, 1, 1]
    assert sleeps == [30.0, 15.0]



def test_missing_counts_distinct_uncached_texts(client, tmp_path):
    embedder = Embedder("bge-m3", client=client, cache_dir=tmp_path)
    assert embedder.missing(["الاكل طيب", "الاكل طيب", "خدمة سيئة"]) == 2
    embedder.embed(["الاكل طيب"])
    assert embedder.missing(["الاكل طيب", "خدمة سيئة"]) == 1


def test_save_false_reads_the_cache_file_but_never_writes_it(tmp_path):
    first, second = list(VECTORS)[:2]
    Embedder("bge-m3", client=FakeClient(), cache_dir=tmp_path).embed([first])
    before = next(tmp_path.iterdir()).read_bytes()
    embedder = Embedder("bge-m3", client=FakeClient(), cache_dir=tmp_path, save=False)
    embedder.embed([first, second])
    assert embedder.new_texts == 1  # `first` came from the file
    assert next(tmp_path.iterdir()).read_bytes() == before
