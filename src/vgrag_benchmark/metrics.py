"""Retrieval metrics: each query has exactly one relevant document."""

from __future__ import annotations


def recall_at_k(ranked_ids: list[list[int]], gold_ids: list[int], k: int) -> float:
    if not ranked_ids:
        return 0.0
    hits = sum(1 for ranked, gold in zip(ranked_ids, gold_ids) if gold in ranked[:k])
    return hits / len(ranked_ids)


def mean_reciprocal_rank(ranked_ids: list[list[int]], gold_ids: list[int], k: int | None = None) -> float:
    if not ranked_ids:
        return 0.0
    total = 0.0
    for ranked, gold in zip(ranked_ids, gold_ids):
        window = ranked[:k] if k is not None else ranked
        if gold in window:
            total += 1.0 / (window.index(gold) + 1)
    return total / len(ranked_ids)
