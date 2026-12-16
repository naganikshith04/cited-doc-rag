import hashlib

import pytest

from citedrag.parsing import chunk_document, parse_document
from citedrag.store import Store, fts_query


def add(store, name, text, size=100, overlap=10):
    data = text.encode()
    sha = hashlib.sha256(data).hexdigest()
    chunks = chunk_document(sha[:12], parse_document(name, data), size, overlap)
    store.add_doc(sha[:12], name, sha, chunks)
    return sha[:12], chunks


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "s.db")


@pytest.mark.parametrize(
    "query",
    ['"', "-foo", "a:b", "AND OR NOT", "()", "", "' OR 1=1 --", "*", "NEAR(a b)", 'x"y', "col:term^2", "\\"],
)
def test_hostile_queries_never_raise(store, query):
    add(store, "a.txt", "alpha beta gamma. delta epsilon.")
    assert isinstance(store.bm25(query, 5), list)


def test_fts_query_shape():
    assert fts_query("hello -world") == '"hello" OR "world"'
    assert fts_query("AND OR NOT") == ""


def test_doc_filter_applies_before_top_k(store):
    _, a_chunks = add(store, "a.txt", "banana banana banana banana banana.")
    text_b = " ".join(f"Sentence {i} mentions a banana in passing." for i in range(8))
    b, b_chunks = add(store, "b.txt", text_b, size=60, overlap=0)
    assert len(b_chunks) >= 3
    top_global = store.bm25("banana", 1)[0][0]
    assert top_global == a_chunks[0].id  # best global match lives in doc A
    filtered = store.bm25("banana", 3, doc_ids=[b])
    assert len(filtered) == 3
    assert {c for c, _ in filtered} <= {c.id for c in b_chunks}
    assert [r for _, r in filtered] == [1, 2, 3]


def test_reingest_is_idempotent(store):
    d, _ = add(store, "a.txt", "alpha beta. gamma delta. epsilon zeta.")
    before = store.counts()
    add(store, "a.txt", "alpha beta. gamma delta. epsilon zeta.")
    assert store.counts() == before
    assert len(store.bm25("alpha", 5)) >= 1


def test_delete_removes_chunks_and_fts_entries(store):
    d, _ = add(store, "a.txt", "unique zebra token here.")
    assert store.bm25("zebra", 5)
    assert store.delete_doc(d) is True
    assert store.counts()["chunks"] == 0
    assert store.bm25("zebra", 5) == []
    assert store.delete_doc(d) is False


def test_meta_roundtrip_and_parameterised_ids(store):
    store.set_meta("embed_model", "m")
    assert store.get_meta("embed_model") == "m"
    assert store.get_chunks(["' OR 1=1 --"]) == {}


def test_explicit_empty_doc_filter_returns_nothing(store):
    add(store, "a.txt", "banana banana banana.")
    assert store.bm25("banana", 5) and store.bm25("banana", 5, doc_ids=[]) == []
