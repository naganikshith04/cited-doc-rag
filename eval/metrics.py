"""Pure metric functions (hand-checkable)."""

from __future__ import annotations

import math
import statistics


def hit_at_k(ranked: list[str], gold: set[str], k: int) -> bool:
    return any(c in gold for c in ranked[:k])


def reciprocal_rank(ranked: list[str], gold: set[str]) -> float:
    for i, c in enumerate(ranked, start=1):
        if c in gold:
            return 1.0 / i
    return 0.0


def recall_at_k(rankings: list[list[str]], golds: list[set[str]], k: int) -> tuple[int, int]:
    """Returns (questions with a gold chunk in the top k, total questions)."""
    return sum(hit_at_k(r, g, k) for r, g in zip(rankings, golds)), len(rankings)


def mrr(rankings: list[list[str]], golds: list[set[str]]) -> float:
    return sum(reciprocal_rank(r, g) for r, g in zip(rankings, golds)) / len(rankings) if rankings else 0.0


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def abstention_rate(abstained: list[bool]) -> float:
    return sum(abstained) / len(abstained) if abstained else 0.0


def citation_precision(cited: list[str], gold: set[str]) -> float | None:
    """Share of cited chunk IDs that are gold chunks; None when nothing was cited."""
    if not cited:
        return None
    return sum(c in gold for c in cited) / len(cited)


def mean_std(values: list[float]) -> tuple[float, float]:
    if not values:
        return (0.0, 0.0)
    return (statistics.fmean(values), statistics.pstdev(values))
