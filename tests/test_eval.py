import csv
import json
from collections import Counter

import pytest

from citedrag.config import Settings, Thresholds
from eval import metrics
from eval.data import build_corpus, load_questions, load_splits, resolve_gold, validate_question
from eval.run import main

QUESTIONS = load_questions()


def test_schema_and_counts():
    errors = [e for q in QUESTIONS for e in validate_question(q)]
    assert errors == []
    assert len({q["id"] for q in QUESTIONS}) == len(QUESTIONS)
    assert sum(q["answerable"] for q in QUESTIONS) == 50
    assert sum(not q["answerable"] for q in QUESTIONS) == 10
    counts = Counter(q["category"] for q in QUESTIONS)
    assert counts["unanswerable"] == 10 and counts["multi_chunk"] >= 10
    assert counts["paraphrase"] >= 10 and counts["lure"] >= 3


def test_schema_validator_catches_problems():
    assert validate_question({"id": "x"})
    bad = {"id": "x", "question": "q", "category": "single", "answerable": True, "gold": [], "facts": ["f"]}
    assert validate_question(bad)
    leak = {"id": "x", "question": "q", "category": "unanswerable", "answerable": False,
            "gold": [{"doc": "d", "quote": "z"}], "facts": []}
    assert validate_question(leak)


@pytest.mark.parametrize("size", [150, 300, 600, 800])
def test_every_gold_span_resolves_at_any_chunk_size(size):
    corpus = build_corpus(size, int(size * 0.15))
    for q in QUESTIONS:
        if not q["answerable"]:
            assert q["gold"] == []
            continue
        spans, ids = resolve_gold(q, corpus)
        assert ids, q["id"]
        assert len(spans) == len(q["gold"])
        for doc, start, end in spans:
            assert 0 <= start < end <= len(corpus[doc].parsed.text)
            assert any(g["quote"] == corpus[doc].parsed.text[start:end] for g in q["gold"])


def test_multi_chunk_questions_resolve_to_distinct_chunks_at_default_size():
    corpus = build_corpus(800, 120)
    multi = [q for q in QUESTIONS if q["category"] == "multi_chunk"]
    assert len(multi) >= 10
    for q in multi:
        _, ids = resolve_gold(q, corpus)
        assert len(ids) >= 2, q["id"]


def test_splits_are_disjoint_and_cover_every_question():
    splits = load_splits()
    dev, held = set(splits["dev"]), set(splits["heldout"])
    assert not dev & held
    assert dev | held == {q["id"] for q in QUESTIONS}
    assert len(splits["dev"]) == len(dev) and len(splits["heldout"]) == len(held)


def test_metric_functions_hand_computed():
    ranks = [["a", "b"], ["c", "d"], ["x"]]
    golds = [{"b"}, {"z"}, {"x"}]
    assert metrics.recall_at_k(ranks, golds, 1) == (1, 3)
    assert metrics.recall_at_k(ranks, golds, 2) == (2, 3)
    assert metrics.mrr(ranks, golds) == pytest.approx(0.5)
    lo, hi = metrics.wilson(8, 10)
    assert lo == pytest.approx(0.490, abs=1e-3) and hi == pytest.approx(0.943, abs=1e-3)
    assert metrics.wilson(0, 0) == (0.0, 0.0)
    assert metrics.wilson(0, 10)[0] == 0.0 and metrics.wilson(10, 10)[1] == 1.0
    assert metrics.abstention_rate([True, False, True, True]) == 0.75
    assert metrics.citation_precision(["a", "b", "c", "d"], {"a", "d"}) == 0.5
    assert metrics.citation_precision([], {"a"}) is None
    m, s = metrics.mean_std([1.0, 3.0])
    assert m == 2.0 and s == 1.0


def test_offline_smoke_run_is_flagged_and_matches_service_thresholds(tmp_path):
    assert main(["--offline", "--out-dir", str(tmp_path)]) == 0
    res = json.loads((tmp_path / "smoke.json").read_text(encoding="utf-8"))
    assert res["smoke"] is True and "NOT results" in res["note"]
    assert res["models"] == {"generator": "fake-generator", "embedder": "fake-embedder"}
    assert res["counts"]["answerable"] == 50 and res["counts"]["unanswerable"] == 10
    for split in ("all", "dev", "heldout"):
        for mode in ("bm25", "dense", "hybrid"):
            r = res["retrieval"][split][mode]
            assert {"recall_at_5", "hits", "n", "wilson95", "mrr"} <= set(r)
        assert {"on", "off"} <= set(res["generation"][split])
    assert res["retrieval"]["all"]["hybrid"]["n"] == 50
    assert set(res["chunk_size_ablation"]) == {"300", "600", "800"}
    # thresholds recorded in the results are the ones the service uses by default
    assert res["thresholds"] == Thresholds().to_dict() == Settings().thresholds.to_dict()
    assert (tmp_path / "smoke.md").read_text(encoding="utf-8").startswith("# SMOKE TEST")
    rows = list(csv.DictReader((tmp_path / "smoke_spot_check.csv").open(encoding="utf-8")))
    assert len(rows) == 10
