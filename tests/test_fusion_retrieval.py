import pytest

from citedrag.fusion import rrf_fuse
from citedrag.ollama_client import OllamaUnavailable
from conftest import DOC_A, DOC_B


def test_rrf_hand_computed_scores():
    fused = rrf_fuse([["a", "b", "c"], ["b", "a", "d"]], k=60)
    scores = {f.chunk_id: f.score for f in fused}
    assert scores["a"] == pytest.approx(1 / 61 + 1 / 62, abs=1e-9)
    assert scores["b"] == pytest.approx(1 / 62 + 1 / 61, abs=1e-9)
    assert scores["c"] == pytest.approx(1 / 63, abs=1e-9)
    assert [f.chunk_id for f in fused] == ["a", "b", "c", "d"]  # a/b tie -> id; c/d tie -> id


def test_item_in_both_lists_outranks_single_list_items():
    fused = rrf_fuse([["a", "b"], ["c", "b"]])
    assert fused[0].chunk_id == "b"
    assert fused[0].ranks == (2, 2)
    assert fused[0].score == pytest.approx(2 / 62, abs=1e-9)


def test_tie_break_by_best_rank_then_id():
    fused = rrf_fuse([["x", "y"], ["z"]])
    assert [f.chunk_id for f in fused] == ["x", "z", "y"]
    assert rrf_fuse([["x", "y"], ["z"]]) == fused  # deterministic


def test_disjoint_identical_and_empty_inputs():
    assert rrf_fuse([]) == []
    assert rrf_fuse([[], []]) == []
    ident = rrf_fuse([["a", "b"], ["a", "b"]])
    assert [f.chunk_id for f in ident] == ["a", "b"]
    assert ident[0].score == pytest.approx(2 / 61, abs=1e-9)
    disjoint = rrf_fuse([["a"], ["b"]])
    assert [f.chunk_id for f in disjoint] == ["a", "b"]
    assert disjoint[0].ranks == (1, None)


def test_duplicate_ids_within_a_list_count_once():
    fused = rrf_fuse([["a", "a", "b"]])
    assert fused[0].score == pytest.approx(1 / 61, abs=1e-9)
    assert fused[1].chunk_id == "b" and fused[1].score == pytest.approx(1 / 63, abs=1e-9)


@pytest.fixture
def loaded(pipeline):
    pipeline.ingest("a.txt", DOC_A.encode())
    pipeline.ingest("b.txt", DOC_B.encode())
    return pipeline


def test_hybrid_provenance_matches_the_retrievers(loaded):
    q = "exact nearest neighbour search"
    res = loaded.retriever.retrieve(q, k=5, mode="hybrid")
    bm = dict(loaded.store.bm25(q, 50))
    de = dict(loaded.dense.search(q, 50))
    assert res.degraded is None and res.hits
    for i, h in enumerate(res.hits, start=1):
        assert h.fused_rank == i
        assert h.bm25_rank == bm.get(h.chunk_id)
        assert h.dense_rank == de.get(h.chunk_id)
        assert h.rrf_score > 0
    both = [h for h in res.hits if h.bm25_rank and h.dense_rank]
    assert both and res.hits[0] in both


def test_single_modes(loaded):
    q = "banana fruit"
    bm = loaded.retriever.retrieve(q, k=3, mode="bm25").hits
    de = loaded.retriever.retrieve(q, k=3, mode="dense").hits
    assert bm and all(h.dense_rank is None for h in bm)
    assert de and all(h.bm25_rank is None for h in de)
    with pytest.raises(ValueError):
        loaded.retriever.retrieve(q, mode="nope")


def test_dense_failure_degrades_to_bm25_honestly(loaded, fake):
    fake.fail_embed = True
    res = loaded.retriever.retrieve("banana fruit", k=3, mode="hybrid")
    assert res.degraded == "bm25_only"
    assert res.hits and all(h.dense_rank is None for h in res.hits)
    with pytest.raises(OllamaUnavailable):
        loaded.retriever.retrieve("banana fruit", k=3, mode="dense")
