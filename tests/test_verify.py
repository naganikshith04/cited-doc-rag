import json
import random

import pytest

from citedrag.config import Thresholds
from citedrag.parsing import sentence_spans
from citedrag.verify import verify_answer
from conftest import DOC_A
from eval.data import build_corpus

TH = Thresholds()
C1 = (
    "FAISS IndexFlatIP performs exact search using the inner product. "
    "The cache holds 5% of all entries. Ollama serves the embedding model locally."
)
UNRELATED = "Bananas are yellow fruit grown in tropical climates and sold in markets."


def verdict(text, cites, chunks=None):
    out, rejected = verify_answer([{"text": text, "citations": cites}], chunks or {"c1id": C1, "u": UNRELATED}, TH)
    return out[0], rejected


@pytest.mark.parametrize(
    "text,cites,expected,rejected",
    [
        ("FAISS performs exact search.", ["zzz"], "rejected", 1),  # fabricated ID
        ("FAISS performs exact search using inner product.", ["u"], "rejected", 1),  # valid ID, unrelated text
        ("The cache holds 50% of all entries.", ["c1id"], "rejected", 1),  # 5% vs 50%
        ("The cache holds 5% of all entries.", ["c1id"], "supported", 0),
        ("FAISS runs an exact search using inner product.", ["c1id"], "supported", 0),  # paraphrase
        ("The embedding model runs locally on the machine.", [], "uncited", 0),
        ("Yes.", [], "noclaim", 0),
        ("FAISS performs exact search using inner product.", ["bad", "c1id"], "supported", 1),  # multi-citation
        ("FAISS performs exact search with quantum annealing hardware accelerators.", ["c1id"], "partial", 0),
    ],
)
def test_verdict_table(text, cites, expected, rejected):
    v, n = verdict(text, cites)
    assert v["verdict"] == expected, v
    assert n == rejected


def test_fabricated_id_is_reported_with_reason():
    v, _ = verdict("FAISS performs exact search.", ["zzz"])
    assert v["rejected_citations"] == ["zzz"] and "not among the retrieved" in v["reason"]


def test_span_offsets_slice_back_to_matched_text():
    v, _ = verdict("FAISS runs an exact search using inner product.", ["c1id"])
    s, e = v["span"]["start"], v["span"]["end"]
    assert C1[s:e].startswith("FAISS IndexFlatIP performs exact search")
    assert v["supporting_chunk"] == "c1id" and v["matched"]
    words = {C1[a:b].lower() for a, b in v["matched"]}
    assert {"exact", "search", "inner", "product"} <= words
    assert all(s <= a < b <= e for a, b in v["matched"])


def test_entail_hook_can_downgrade_support():
    out, _ = verify_answer(
        [{"text": "FAISS performs exact search using inner product.", "citations": ["c1id"]}],
        {"c1id": C1}, TH, entail=lambda s, c: False,
    )
    assert out[0]["verdict"] == "partial"


def test_entail_model_must_differ_from_generator(settings, fake):
    from dataclasses import replace

    from citedrag.service import build_pipeline

    with pytest.raises(ValueError):
        build_pipeline(replace(settings, entail_model=settings.gen_model), client=fake)


def good(text="FAISS performs exact nearest neighbour search with flat indexes.", cite="c1"):
    return json.dumps({"answer_sentences": [{"text": text, "citations": [cite]}], "abstain": False})


def test_retry_then_success_feeds_failures_back(pipeline, fake):
    pipeline.ingest("a.txt", DOC_A.encode())
    fake.replies.extend([good(cite="c99"), good()])
    res = pipeline.ask("exact nearest neighbour search")
    assert res["grounded"] is True and res["attempts"] == 2
    assert "failed verification" in fake.chat_calls[1]["messages"][-1]["content"]
    assert "FAISS performs exact" in fake.chat_calls[1]["messages"][-1]["content"]


def test_retry_then_fail_returns_failing_sentences_never_dropped(pipeline, fake):
    pipeline.ingest("a.txt", DOC_A.encode())
    fake.replies.extend([good(cite="c99"), good(cite="c99")])
    res = pipeline.ask("exact nearest neighbour search")
    assert res["grounded"] is False and res["attempts"] == 2
    assert len(res["answer_sentences"]) == 1 and len(res["failing_sentences"]) == 1
    assert res["failing_sentences"][0]["verdict"] == "rejected"
    assert res["rejected_citation_count"] == 1


def test_abstention_path(pipeline, fake):
    pipeline.ingest("a.txt", DOC_A.encode())
    fake.replies.append(json.dumps({"answer_sentences": [], "abstain": True}))
    res = pipeline.ask("exact nearest neighbour search")
    assert res["abstained"] and not res["grounded"] and "Insufficient evidence" in res["abstain_message"]


def _pairs():
    corpus = build_corpus(300, 45)
    pairs = []
    for doc in corpus.values():
        text = doc.parsed.text
        for s, e in sentence_spans(text):
            sent = text[s:e]
            if sent.startswith("#"):
                continue
            chunk = next((c for c in doc.chunks if c.char_start <= s and c.char_end >= e), None)
            if chunk is not None:
                pairs.append((doc.name, sent, chunk))
    return corpus, pairs


def test_fault_injection_swapped_citations_are_caught():
    """Swap each correct citation for a chunk from a different document.

    Stated bounds: at least 95% of swaps must not be accepted as `supported`,
    and at most 5% of the original (correct) answers may be falsely rejected.
    """
    corpus, pairs = _pairs()
    assert len(pairs) >= 40
    rng = random.Random(0)
    all_chunks = [(d.name, c) for d in corpus.values() for c in d.chunks]
    false_rejects = 0
    caught = 0
    for name, sent, chunk in pairs:
        words = sent.split()
        for variant in (sent, " ".join(words[: max(4, int(len(words) * 0.7))])):
            out, _ = verify_answer([{"text": variant, "citations": [chunk.id]}], {chunk.id: chunk.text}, TH)
            if out[0]["verdict"] != "supported":
                false_rejects += 1
        other = rng.choice([c for n, c in all_chunks if n != name])
        out, _ = verify_answer([{"text": sent, "citations": [other.id]}], {other.id: other.text}, TH)
        caught += out[0]["verdict"] != "supported"
    assert false_rejects / (2 * len(pairs)) <= 0.05
    assert caught / len(pairs) >= 0.95


def test_mixed_citation_with_a_fabricated_id_is_retried():
    from citedrag.verify import failing
    v, n = verdict("FAISS performs exact search using inner product.", ["bad", "c1id"])
    assert v["verdict"] == "supported" and n == 1
    assert failing([v]) == [v]  # the fabricated ID still triggers a retry and keeps grounded false
