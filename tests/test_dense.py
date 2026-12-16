import hashlib
import threading

import pytest

from citedrag.dense import DenseIndex
from citedrag.ollama_client import Gateway, OllamaUnavailable
from citedrag.parsing import chunk_document, parse_document
from citedrag.store import Store, faiss_id_for
from citedrag.testing import FakeOllama

TEXTS = {
    "a.txt": "FAISS flat index performs exact search. Inner product equals cosine on normalised vectors. "
    "Quantisation compresses vectors into short codes.",
    "b.txt": "SQLite full text search ranks rows with bm25. Triggers keep the external content index in sync. "
    "Porter stemming reduces words to their roots.",
}


def add(store, dense, name, text, size=80):
    data = text.encode()
    sha = hashlib.sha256(data).hexdigest()
    chunks = chunk_document(sha[:12], parse_document(name, data), size, 10)
    store.add_doc(sha[:12], name, sha, chunks)
    dense.add(chunks)
    return sha[:12], chunks


@pytest.fixture
def env(tmp_path):
    fake = FakeOllama()
    store = Store(tmp_path / "s.db")
    dense = DenseIndex(store, Gateway(fake, "embed-a", "gen"), tmp_path / "i.faiss")
    docs = {n: add(store, dense, n, t) for n, t in TEXTS.items()}
    return fake, store, dense, docs, tmp_path


def test_nearest_neighbour_of_own_text_is_itself(env):
    _, _, dense, docs, _ = env
    for _, chunks in docs.values():
        for c in chunks:
            assert dense.search(c.text, 3)[0] == (c.id, 1)


def test_k_larger_than_index_returns_all_without_minus_one(env):
    _, store, dense, _, _ = env
    res = dense.search("exact search", 1000)
    assert len(res) == store.chunk_count()
    assert len({c for c, _ in res}) == len(res)
    assert [r for _, r in res] == list(range(1, len(res) + 1))


def test_doc_filter(env):
    _, _, dense, docs, _ = env
    a_id, a_chunks = docs["a.txt"]
    res = dense.search("bm25 triggers stemming", 10, doc_ids=[a_id])
    assert res and {c for c, _ in res} <= {c.id for c in a_chunks}


@pytest.mark.parametrize("damage", ["delete", "corrupt"])
def test_missing_or_corrupt_index_self_heals(env, damage):
    fake, store, dense, _, tmp = env
    before = dense.search("exact search", 1)
    path = tmp / "i.faiss"
    if damage == "delete":
        path.unlink()
    else:
        path.write_bytes(b"garbage not a faiss index")
    calls = len(fake.embed_calls)
    healed = DenseIndex(store, Gateway(fake, "embed-a", "gen"), path)
    assert healed.search("exact search", 1) == before
    assert len(fake.embed_calls) > calls + 1  # rebuild embedded the chunks


def test_count_mismatch_triggers_rebuild(env):
    fake, store, dense, docs, tmp = env
    _, chunks = docs["a.txt"]
    dense.remove([faiss_id_for(chunks[0].id)])
    other = DenseIndex(store, Gateway(fake, "embed-a", "gen"), tmp / "i.faiss")
    assert other.sync() is True
    assert other.index.ntotal == store.chunk_count()


def test_changed_model_triggers_rebuild(env):
    fake, store, _, _, tmp = env
    other = DenseIndex(store, Gateway(fake, "embed-b", "gen"), tmp / "i.faiss")
    assert other.sync() is True
    assert store.get_meta("embed_model") == "embed-b"
    same = DenseIndex(store, Gateway(fake, "embed-b", "gen"), tmp / "i.faiss")
    assert same.sync() is False


def test_unavailable_embedder_raises_typed_error(env):
    fake, _, dense, _, _ = env
    fake.fail_embed = True
    with pytest.raises(OllamaUnavailable):
        dense.search("anything", 3)


def test_concurrent_add_and_search(env):
    _, store, dense, _, _ = env
    errors = []

    def worker(n):
        try:
            for i in range(5):
                add(store, dense, f"t{n}_{i}.txt", f"thread {n} document {i} about vectors and ranking.")
                dense.search("vectors ranking", 5)
        except Exception as exc:  # pragma: no cover - failure path
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(n,)) for n in range(4)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert not errors
    assert dense.index.ntotal == store.chunk_count()


def test_explicit_empty_doc_filter_returns_nothing(env):
    _, _, dense, _, _ = env
    assert dense.search("exact search", 5) and dense.search("exact search", 5, doc_ids=[]) == []
