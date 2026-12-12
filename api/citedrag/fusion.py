"""Reciprocal Rank Fusion, written from the definition: score = sum over lists of 1 / (k + rank)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Fused:
    chunk_id: str
    score: float
    best_rank: int
    ranks: tuple[int | None, ...]  # rank in each input list, None when absent


def rrf_fuse(rankings: list[list[str]], k: int = 60) -> list[Fused]:
    """Each ranking is a list of chunk IDs, best first (rank = position + 1).

    Order: higher score first; ties by best single rank, then by chunk ID (deterministic).
    """
    scores: dict[str, float] = {}
    ranks: dict[str, list[int | None]] = {}
    for li, ranking in enumerate(rankings):
        seen: set[str] = set()
        for pos, cid in enumerate(ranking):
            if cid in seen:
                continue
            seen.add(cid)
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + pos + 1)
            ranks.setdefault(cid, [None] * len(rankings))[li] = pos + 1
    fused = [
        Fused(cid, scores[cid], min(r for r in ranks[cid] if r is not None), tuple(ranks[cid])) for cid in scores
    ]
    fused.sort(key=lambda f: (-round(f.score, 12), f.best_rank, f.chunk_id))
    return fused
