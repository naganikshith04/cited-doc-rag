"""retrieve(query, k, doc_ids, mode): BM25, dense or RRF-fused, with honest degradation."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass

from .dense import DenseIndex
from .fusion import rrf_fuse
from .ollama_client import OllamaUnavailable
from .store import Store

MODES = ("bm25", "dense", "hybrid")


@dataclass(frozen=True)
class Hit:
    chunk_id: str
    bm25_rank: int | None
    dense_rank: int | None
    rrf_score: float
    fused_rank: int


@dataclass
class RetrievalResult:
    hits: list[Hit]
    degraded: str | None = None


class Retriever:
    def __init__(self, store: Store, dense: DenseIndex, rrf_k: int = 60, candidate_k: int = 50):
        self.store = store
        self.dense = dense
        self.rrf_k = rrf_k
        self.candidate_k = candidate_k

    def retrieve(self, query: str, k: int = 5, doc_ids: list[str] | None = None, mode: str = "hybrid") -> RetrievalResult:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        cand = max(self.candidate_k, k)
        bm: list[tuple[str, int]] | None = None
        de: list[tuple[str, int]] | None = None
        degraded: str | None = None
        if mode in ("bm25", "hybrid"):
            try:
                bm = self.store.bm25(query, cand, doc_ids)
            except sqlite3.Error:
                if mode == "bm25":
                    raise
                degraded = "dense_only"
        if mode in ("dense", "hybrid"):
            try:
                de = self.dense.search(query, cand, doc_ids)
            except OllamaUnavailable:
                if mode == "dense" or bm is None:
                    raise
                degraded = "bm25_only"
        lists = [x for x in (bm, de) if x is not None]
        bm_rank = dict(bm or [])
        de_rank = dict(de or [])
        fused = rrf_fuse([[cid for cid, _ in lst] for lst in lists], self.rrf_k)
        hits = [
            Hit(f.chunk_id, bm_rank.get(f.chunk_id), de_rank.get(f.chunk_id), f.score, i)
            for i, f in enumerate(fused[:k], start=1)
        ]
        return RetrievalResult(hits, degraded)
