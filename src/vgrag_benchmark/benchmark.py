"""Orchestrates embedding, indexing, retrieval and scoring for a set of models."""

from __future__ import annotations

import time
from dataclasses import dataclass

from .data import BenchmarkData
from .embedders import Embedder
from .index import FaissIndex
from .metrics import mean_reciprocal_rank, recall_at_k

DEFAULT_RECALL_KS = (1, 5, 10)


@dataclass
class ModelResult:
    model: str
    num_corpus: int
    num_queries: int
    embed_seconds: float
    search_seconds: float
    recall_at_k: dict[int, float]
    mrr: float

    def as_row(self) -> dict:
        row = {
            "model": self.model,
            "corpus": self.num_corpus,
            "queries": self.num_queries,
            "mrr": round(self.mrr, 4),
        }
        for k, value in sorted(self.recall_at_k.items()):
            row[f"recall@{k}"] = round(value, 4)
        row["embed_s"] = round(self.embed_seconds, 1)
        row["search_s"] = round(self.search_seconds, 2)
        return row

    def to_json_dict(self) -> dict:
        return {
            "model": self.model,
            "num_corpus": self.num_corpus,
            "num_queries": self.num_queries,
            "embed_seconds": self.embed_seconds,
            "search_seconds": self.search_seconds,
            "mrr": self.mrr,
            "recall_at_k": {str(k): v for k, v in sorted(self.recall_at_k.items())},
        }


def run_benchmark(
    models: dict[str, Embedder],
    data: BenchmarkData,
    top_k: int = 10,
    recall_ks: tuple[int, ...] = DEFAULT_RECALL_KS,
    use_cache: bool = True,
    dataset_tag: str = "default",
) -> list[ModelResult]:
    results = []
    for name, embedder in models.items():
        if not embedder.is_available():
            reason = f"set ${embedder.requires_env}" if embedder.requires_env else "not found locally yet"
            print(f"skipping {name}: {reason}")
            continue

        t0 = time.perf_counter()
        corpus_vectors = embedder.embed(
            data.corpus_texts,
            kind="passage",
            cache_key=f"{name}:{dataset_tag}:corpus:{len(data.corpus_texts)}",
            use_cache=use_cache,
        )
        query_vectors = embedder.embed(
            data.query_texts,
            kind="query",
            cache_key=f"{name}:{dataset_tag}:query:{len(data.query_texts)}",
            use_cache=use_cache,
        )
        embed_seconds = time.perf_counter() - t0

        t0 = time.perf_counter()
        index = FaissIndex(corpus_vectors, data.corpus_ids)
        ranked_ids = index.search(query_vectors, top_k=max(top_k, *recall_ks))
        search_seconds = time.perf_counter() - t0

        results.append(
            ModelResult(
                model=name,
                num_corpus=len(data.corpus_ids),
                num_queries=len(data.query_ids),
                embed_seconds=embed_seconds,
                search_seconds=search_seconds,
                recall_at_k={k: recall_at_k(ranked_ids, data.gold_ids, k) for k in recall_ks},
                mrr=mean_reciprocal_rank(ranked_ids, data.gold_ids, k=top_k),
            )
        )
    return results
